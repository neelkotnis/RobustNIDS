import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from conftest import make_flows
from robustnids.models import mlp, numpy_logreg, registry


def _small_problem(seed: int = 0, rows: int = 400, features: int = 5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, features))
    true_weights = rng.normal(size=features)
    y = (rng.random(rows) < numpy_logreg.sigmoid(X @ true_weights - 0.5)).astype(int)
    return X, y


def test_gradients_match_finite_differences() -> None:
    X, y = _small_problem()
    rng = np.random.default_rng(1)
    weights, bias = rng.normal(size=X.shape[1]), 0.3
    sample_weight = rng.uniform(0.5, 2.0, len(y))
    args = (X, y.astype(float), sample_weight, 0.01)

    _, grad_w, grad_b = numpy_logreg.loss_and_gradients(weights, bias, *args)

    eps = 1e-6
    for i in range(len(weights)):
        step = np.zeros_like(weights)
        step[i] = eps
        plus = numpy_logreg.loss_and_gradients(weights + step, bias, *args)[0]
        minus = numpy_logreg.loss_and_gradients(weights - step, bias, *args)[0]
        assert grad_w[i] == pytest.approx((plus - minus) / (2 * eps), rel=1e-5)
    plus = numpy_logreg.loss_and_gradients(weights, bias + eps, *args)[0]
    minus = numpy_logreg.loss_and_gradients(weights, bias - eps, *args)[0]
    assert grad_b == pytest.approx((plus - minus) / (2 * eps), rel=1e-5)


def test_loss_is_stable_for_extreme_logits() -> None:
    X = np.array([[1000.0], [-1000.0]])
    y = np.array([0.0, 1.0])

    loss, grad_w, _ = numpy_logreg.loss_and_gradients(
        np.array([1.0]), 0.0, X, y, np.ones(2), 0.0
    )

    assert np.isfinite(loss) and np.isfinite(grad_w).all()


def test_hessian_matches_finite_differences_of_the_gradient() -> None:
    X, y = _small_problem()
    rng = np.random.default_rng(2)
    weights, bias = rng.normal(size=X.shape[1]), -0.2
    sample_weight = rng.uniform(0.5, 2.0, len(y))
    targets, l2 = y.astype(float), 0.01

    def gradient(theta: np.ndarray) -> np.ndarray:
        _, gw, gb = numpy_logreg.loss_and_gradients(
            theta[:-1], theta[-1], X, targets, sample_weight, l2
        )
        return np.append(gw, gb)

    theta = np.append(weights, bias)
    analytic = numpy_logreg.hessian(weights, bias, X, sample_weight, l2)
    eps = 1e-6
    for i in range(len(theta)):
        step = np.zeros_like(theta)
        step[i] = eps
        numeric = (gradient(theta + step) - gradient(theta - step)) / (2 * eps)
        np.testing.assert_allclose(analytic[:, i], numeric, rtol=1e-5, atol=1e-8)


def _collinear_problem(rows: int = 20_000):
    """Strongly correlated features and 5% positives: hard for gradient descent."""
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(rows, 5))
    X = latent @ rng.normal(size=(5, 20)) + 0.05 * rng.normal(size=(rows, 20))
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    logit = 3 * latent[:, 0] - 2 * latent[:, 1] - 4.0
    y = (rng.random(rows) < numpy_logreg.sigmoid(logit)).astype(int)
    return X, y


def test_numpy_model_with_defaults_reaches_the_scikit_learn_optimum() -> None:
    """Regression test: a gradient-descent version stalled far from this optimum."""
    X, y = _collinear_problem()
    weights = registry.balanced_sample_weight(y.astype(bool))
    l2 = 1e-6

    ours = numpy_logreg.NumpyLogisticRegression(l2=l2).fit(X, y, sample_weight=weights)
    # scikit-learn minimises sum(s * loss) + ||w||^2 / (2C); dividing by n gives
    # our objective when C = 1 / (l2 * n).
    reference = LogisticRegression(C=1 / (l2 * len(y)), tol=1e-10, max_iter=10_000)
    reference.fit(X, y, sample_weight=weights)

    assert ours.n_iter_ < ours.max_iter
    np.testing.assert_allclose(
        ours.predict_proba(X)[:, 1], reference.predict_proba(X)[:, 1], atol=1e-4
    )


def test_newton_iterations_never_increase_the_loss() -> None:
    X, y = _collinear_problem(rows=5_000)

    model = numpy_logreg.NumpyLogisticRegression().fit(X, y)

    assert (np.diff(model.loss_history_) <= 0).all()
    assert model.gradient_norm_ < model.tol


def test_balanced_weights_give_each_class_equal_total_weight() -> None:
    is_attack = np.array([True] + [False] * 9)

    weights = registry.balanced_sample_weight(is_attack)

    assert weights[is_attack].sum() == pytest.approx(weights[~is_attack].sum())
    assert weights.mean() == pytest.approx(1.0)


def test_balanced_weights_need_both_classes() -> None:
    with pytest.raises(ValueError, match="both benign and attack"):
        registry.balanced_sample_weight(np.zeros(5, dtype=bool))


def _separable_flows():
    flows = make_flows(600, seed=2)
    is_attack = (flows["flow_duration"] > flows["flow_duration"].median()).to_numpy()
    return flows, is_attack


@pytest.fixture
def one_torch_thread():
    """Run torch on one thread, so floating-point sums are always added in one order.

    With several threads, the order can change between two otherwise identical fits.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("name", sorted(registry.MODELS))
@pytest.mark.usefixtures("one_torch_thread")
def test_every_model_learns_a_simple_pattern_reproducibly(name: str) -> None:
    flows, is_attack = _separable_flows()
    train, test = slice(0, 400), slice(400, None)

    def fitted_scores() -> np.ndarray:
        model = registry.build_model(name, "behavioural", seed=7)
        if name == "mlp":
            # Defaults suit 1.4 million rows; 400 rows need small batches to train.
            model.set_params(classifier__batch_size=32)
        registry.fit_model(model, flows.iloc[train], is_attack[train])
        return model.predict_proba(flows.iloc[test])[:, 1]

    scores = fitted_scores()

    assert roc_auc_score(is_attack[test], scores) > 0.95
    np.testing.assert_allclose(scores, fitted_scores())


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        registry.build_model("svm", "behavioural", seed=0)


def test_mlp_stops_early_and_restores_its_best_weights() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 6)).astype(np.float32)
    y = rng.integers(0, 2, 2000)  # pure noise: the holdout loss soon stops improving

    model = mlp.TorchMLPClassifier(max_epochs=50, patience=2, random_state=1).fit(X, y)

    assert model.n_epochs_ < 50
    assert model.best_holdout_loss_ == min(model.holdout_loss_history_)


def test_mlp_respects_sample_weights() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 3)).astype(np.float32)
    y = np.zeros(1000, dtype=int)
    y[:50] = 1  # 5% attacks
    weights = registry.balanced_sample_weight(y.astype(bool))

    unweighted = mlp.TorchMLPClassifier(max_epochs=5).fit(X, y)
    weighted = mlp.TorchMLPClassifier(max_epochs=5).fit(X, y, sample_weight=weights)

    # Balancing lifts the predicted attack probability towards one half.
    assert (
        weighted.predict_proba(X)[:, 1].mean()
        > unweighted.predict_proba(X)[:, 1].mean()
    )
