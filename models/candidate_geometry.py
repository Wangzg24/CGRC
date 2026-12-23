import torch
import torch.nn as nn


class CandidateGeometryResidualProtoNet(nn.Module):
    """
    Candidate Geometry Residual Calibration (CGRC).

    Expected inputs:
        prototypes:  [B, N, D]      candidate prototypes from the baseline
        query:       [B, NQ, D]     query representations from the baseline
        base_scores: [B, NQ, N]     base logits from the baseline

    Main-paper configuration:
        decision_mode="hybrid_geometry"
        geo_eta=0.1
        geo_tau=1.0
        detach_metric=True
        residual_norm="zero_mean"
        alpha_init=0.0
        learnable_alpha=True
        use_shrinkage=True
    """

    def __init__(
        self,
        decision_mode="hybrid_geometry",
        geo_eta=0.1,
        geo_tau=1.0,
        detach_metric=True,
        residual_norm="zero_mean",
        alpha_init=0.0,
        learnable_alpha=True,
        use_shrinkage=True,
    ):
        super().__init__()

        valid_modes = {"base", "geometry", "hybrid_geometry"}
        if decision_mode not in valid_modes:
            raise ValueError(
                f"decision_mode must be one of {sorted(valid_modes)}, "
                f"but got {decision_mode!r}."
            )

        valid_norms = {"none", "zero_mean"}
        if residual_norm not in valid_norms:
            raise ValueError(
                f"residual_norm must be one of {sorted(valid_norms)}, "
                f"but got {residual_norm!r}."
            )

        if geo_eta < 0:
            raise ValueError("geo_eta must be non-negative.")
        if geo_tau <= 0:
            raise ValueError("geo_tau must be positive.")

        self.decision_mode = decision_mode
        self.geo_eta = float(geo_eta)
        self.geo_tau = float(geo_tau)
        self.detach_metric = bool(detach_metric)
        self.residual_norm = residual_norm
        self.use_shrinkage = bool(use_shrinkage)

        alpha = torch.tensor(float(alpha_init))
        if learnable_alpha:
            self.alpha = nn.Parameter(alpha)
        else:
            self.register_buffer("alpha", alpha)

    def forward(
        self,
        prototypes,
        query,
        base_scores,
        return_aux=False,
    ):
        """
        Args:
            prototypes: [B, N, D], produced by the baseline.
            query: [B, NQ, D], produced by the baseline.
            base_scores: [B, NQ, N], base logits.
            return_aux: whether to return intermediate quantities.
        """
        self._check_inputs(prototypes, query, base_scores)
        base_logits = base_scores

        if self.decision_mode == "base":
            if return_aux:
                return base_logits, {
                    "base_logits": base_logits,
                    "alpha": self.alpha.detach(),
                }
            return base_logits

        metric = self._build_candidate_metric(prototypes)
        basis = metric["basis"]
        weights = metric["weights"]

        # Treat the episode-wise SVD basis and shrinkage weights
        # as stop-gradient geometric statistics.
        if self.detach_metric:
            basis = basis.detach()
            weights = weights.detach()

        geo_dist = self._metric_distance(
            query=query,
            prototypes=prototypes,
            basis=basis,
            weights=weights,
        )
        geo_logits = -geo_dist

        if self.decision_mode == "geometry":
            if return_aux:
                return geo_logits, {
                    "base_logits": base_logits,
                    "geo_dist": geo_dist,
                    "geo_logits": geo_logits,
                    "metric_basis": basis,
                    "metric_weights": weights,
                    "metric_eigvals": metric["eigvals"].detach(),
                    "singular_values": metric["singular_values"].detach(),
                    "alpha": self.alpha.detach(),
                }
            return geo_logits

        delta_geo = self._normalize_residual(geo_logits)
        final_logits = base_logits + self.alpha * delta_geo

        if return_aux:
            return final_logits, {
                "base_logits": base_logits,
                "geo_dist": geo_dist,
                "geo_logits": geo_logits,
                "delta_geo": delta_geo,
                "metric_basis": basis,
                "metric_weights": weights,
                "metric_eigvals": metric["eigvals"].detach(),
                "singular_values": metric["singular_values"].detach(),
                "alpha": self.alpha.detach(),
            }

        return final_logits

    @staticmethod
    def _check_inputs(prototypes, query, base_scores):
        if prototypes.dim() != 3:
            raise ValueError("prototypes must have shape [B, N, D].")
        if query.dim() != 3:
            raise ValueError("query must have shape [B, NQ, D].")
        if base_scores.dim() != 3:
            raise ValueError("base_scores must have shape [B, NQ, N].")

        batch_size, num_classes, feature_dim = prototypes.shape
        query_batch, num_queries, query_dim = query.shape
        score_batch, score_queries, score_classes = base_scores.shape

        if batch_size != query_batch or batch_size != score_batch:
            raise ValueError(
                "Batch sizes of prototypes, query, and base_scores must match."
            )
        if feature_dim != query_dim:
            raise ValueError(
                "Feature dimensions of prototypes and query must match."
            )
        if num_queries != score_queries:
            raise ValueError(
                "Query counts of query and base_scores must match."
            )
        if num_classes != score_classes:
            raise ValueError(
                "Class counts of prototypes and base_scores must match."
            )
        if num_classes < 2:
            raise ValueError("CGRC requires at least two candidate classes.")

    def _build_candidate_metric(self, prototypes):
        """
        Construct the episode-adaptive candidate metric.

        Centering:
            p_tilde_i = p_i - mean_j(p_j)

        Thin SVD:
            P_tilde = A Sigma U^T

        Spectral energy:
            lambda_r = sigma_r^2 / N

        Shrinkage:
            w_r = lambda_r / (lambda_r + tau)
        """
        _, num_classes, feature_dim = prototypes.shape

        centered = prototypes - prototypes.mean(dim=1, keepdim=True)

        if hasattr(torch, "linalg"):
            _, singular_values, vh = torch.linalg.svd(
                centered,
                full_matrices=False,
            )
        else:
            _, singular_values, v = torch.svd(centered)
            vh = v.transpose(-2, -1)

        rank = min(num_classes - 1, feature_dim)
        singular_values = singular_values[:, :rank]
        basis = vh[:, :rank, :]

        eigvals = singular_values.square() / float(num_classes)

        if self.use_shrinkage:
            weights = eigvals / (eigvals + self.geo_tau)
        else:
            weights = torch.ones_like(eigvals)

        return {
            "basis": basis,
            "weights": weights,
            "eigvals": eigvals,
            "singular_values": singular_values,
        }

    def _metric_distance(
        self,
        query,
        prototypes,
        basis,
        weights,
    ):
        """
        Compute:
            d_geo(q, p_i) = (q - p_i)^T M (q - p_i),

        where:
            M = eta I + U_R diag(w - eta) U_R^T.
        """
        diff = query.unsqueeze(2) - prototypes.unsqueeze(1)
        euclidean_sq = diff.square().sum(dim=-1)

        # basis stores the rows of U_R^T, with shape [B, R, D].
        projected = torch.einsum(
            "bqnd,brd->bqnr",
            diff,
            basis,
        )

        directional_coeff = weights - self.geo_eta
        directional_term = torch.einsum(
            "bqnr,br->bqn",
            projected.square(),
            directional_coeff,
        )

        geo_dist = self.geo_eta * euclidean_sq + directional_term

        # Numerical safeguard against tiny negative values caused
        # by floating-point error.
        return geo_dist.clamp_min(0.0)

    def _normalize_residual(self, geo_logits):
        if self.residual_norm == "none":
            return geo_logits

        if self.residual_norm == "zero_mean":
            return geo_logits - geo_logits.mean(
                dim=-1,
                keepdim=True,
            )

        raise RuntimeError(
            f"Unsupported residual_norm: {self.residual_norm!r}"
        )