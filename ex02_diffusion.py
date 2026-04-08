import torch
import torch.nn.functional as F
from ex02_helpers import extract
from tqdm import tqdm


def linear_beta_schedule(beta_start, beta_end, timesteps):
    """
    standard linear beta/variance schedule as proposed in the original paper
    """
    return torch.linspace(beta_start, beta_end, timesteps)


# TODO: Transform into task for students
def cosine_beta_schedule(timesteps, s=0.008):
    """
    Cosine schedule as proposed in 'Improved Denoising Diffusion Probabilistic Models'.
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    
    # Calculate alpha_bar (cumulative product) first
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    
    # Derive betas from alpha_bar
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    
    # Clip betas to prevent them from exploding at the very end
    return torch.clip(betas, 0.0001, 0.9999)


def sigmoid_beta_schedule(beta_start, beta_end, timesteps):
    x = torch.linspace(-6, 6, timesteps)
    betas = torch.sigmoid(x) * (beta_end - beta_start) + beta_start
    return betas



class Diffusion:

    # TODO (2.4): Adapt all methods in this class for the conditional case. You can use y=None to encode that you want to train the model fully unconditionally.

    def __init__(self, timesteps, get_noise_schedule, img_size, device=None):
        """
        Takes the number of noising steps, a function for generating a noise schedule as well as the image size as input.
        """
        self.timesteps = timesteps

        self.img_size = img_size
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device == "cuda" and not torch.cuda.is_available():
            device = "cpu"

        self.device = device
        self.betas = get_noise_schedule(self.timesteps).to(self.device)

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        self.posterior_variance = (
                self.betas
                * (1.0 - self.alphas_cumprod_prev)
                / (1.0 - self.alphas_cumprod)
        )


    @torch.no_grad()
    def p_sample(self, model, x, t, t_index, y=None, guidance_w=0.0):
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alpha_hat = extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        sqrt_recip_alpha = extract(self.sqrt_recip_alphas, t, x.shape)

        # --- classifier-free guidance noise prediction ---
        # This implements classifier-free guidance to improve generation quality
        # and strengthen class conditioning without needing a separate classifier
        
        if (y is None) or (guidance_w == 0.0):
            # No guidance: simple unconditional or weakly conditional generation
            eps = model(x, t, y=y)
        else:
            # Classifier-free guidance: combine unconditional and conditional predictions
            
            # 1. Unconditional prediction: "what noise to remove for ANY image"
            #    Represents general image features (edges, colors, shapes)
            eps_uncond = model(x, t, y=y, force_uncond=True)
            
            # 2. Conditional prediction: "what noise to remove for THIS class"
            #    Represents general features + class-specific features
            eps_cond = model(x, t, y=y, force_uncond=False)
            
            # 3. Amplify the difference: extrapolate beyond conditional prediction
            #    Formula: ε = ε_uncond + w × (ε_cond - ε_uncond)
            #    - (ε_cond - ε_uncond) isolates class-specific features
            #    - guidance_w amplifies these features (typical: 3.0-5.0)
            #    - Higher w → stronger class features, better quality, less diversity
            eps = eps_uncond + guidance_w * (eps_cond - eps_uncond)

        # reverse mean (DDPM)
        model_mean = sqrt_recip_alpha * (x - betas_t * eps / sqrt_one_minus_alpha_hat)

        if t_index == 0:
            return model_mean

        noise = torch.randn_like(x)
        posterior_var = extract(self.posterior_variance, t, x.shape)
        return model_mean + torch.sqrt(posterior_var) * noise

    # Algorithm 2 (including returning all images)
    @torch.no_grad()
    def sample(self, model, image_size, batch_size=16, channels=3, y=None, guidance_w=0.0):
        x = torch.randn(
            batch_size,
            channels,
            image_size,
            image_size,
            device=self.device,
        )

        for i in tqdm(reversed(range(self.timesteps)), total=self.timesteps):
            t = torch.full((batch_size,), i, device=self.device, dtype=torch.long)
            x = self.p_sample(model, x, t, i, y=y, guidance_w=guidance_w)

        return x

    # forward diffusion (using the nice property)
    def q_sample(self, x_zero, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_zero)

        sqrt_alpha_hat = extract(self.sqrt_alphas_cumprod, t, x_zero.shape)
        sqrt_one_minus_alpha_hat = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_zero.shape
        )

        return sqrt_alpha_hat * x_zero + sqrt_one_minus_alpha_hat * noise

    def p_losses(self, denoise_model, x_zero, t, y=None, noise=None, loss_type="l1"):
        if noise is None:
            noise = torch.randn_like(x_zero)

        x_noisy = self.q_sample(x_zero, t, noise)
        predicted_noise = denoise_model(x_noisy, t, y=y)

        if loss_type == "l1":
            loss = F.l1_loss(predicted_noise, noise)
        elif loss_type == "l2":
            loss = F.mse_loss(predicted_noise, noise)
        else:
            raise NotImplementedError()

        return loss

