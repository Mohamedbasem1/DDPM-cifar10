import os
import torch
import matplotlib.pyplot as plt

from ex02_diffusion import linear_beta_schedule, cosine_beta_schedule, sigmoid_beta_schedule

def main():
    timesteps = 1000
    beta_start, beta_end = 0.0001, 0.02

    betas_linear = linear_beta_schedule(beta_start, beta_end, timesteps)
    betas_cosine = cosine_beta_schedule(timesteps)
    betas_sigmoid = sigmoid_beta_schedule(beta_start, beta_end, timesteps)

    # Optional: also plot alpha_bar = cumprod(1 - beta)
    def alpha_bar(betas):
        alphas = 1.0 - betas
        return torch.cumprod(alphas, dim=0)

    abar_linear = alpha_bar(betas_linear)
    abar_cosine = alpha_bar(betas_cosine)
    abar_sigmoid = alpha_bar(betas_sigmoid)

    os.makedirs("plots", exist_ok=True)

    # Plot betas
    plt.figure()
    plt.plot(betas_linear.cpu().numpy(), label="linear")
    plt.plot(betas_cosine.cpu().numpy(), label="cosine")
    plt.plot(betas_sigmoid.cpu().numpy(), label="sigmoid")
    plt.title("Beta schedules")
    plt.xlabel("t")
    plt.ylabel("beta_t")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/beta_schedules.png", dpi=200)

    # Plot alpha_bar
    plt.figure()
    plt.plot(abar_linear.cpu().numpy(), label="linear")
    plt.plot(abar_cosine.cpu().numpy(), label="cosine")
    plt.plot(abar_sigmoid.cpu().numpy(), label="sigmoid")
    plt.title("Cumulative product of alphas (alpha_bar)")
    plt.xlabel("t")
    plt.ylabel("alpha_bar_t")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/alpha_bar_schedules.png", dpi=200)

    print("Saved:")
    print(" - plots/beta_schedules.png")
    print(" - plots/alpha_bar_schedules.png")

if __name__ == "__main__":
    main()
