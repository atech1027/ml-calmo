class QueueController:
    """Admission control to maintain rho(t) < 1 - epsilon."""
    def __init__(self, epsilon=0.05):
        self.epsilon = float(epsilon)

    def admit(self, predicted_lambda, predicted_mu):
        rho_hat = 0.0 if predicted_mu <= 1e-6 else predicted_lambda / predicted_mu
        return rho_hat < (1.0 - self.epsilon), rho_hat
