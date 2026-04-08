import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torchvision.transforms import Compose, ToTensor, Lambda, ToPILImage, CenterCrop, Resize
from torchvision import datasets, transforms
from tqdm import tqdm
import numpy as np
from pathlib import Path
import os

from ex02_model import Unet
from ex02_diffusion import Diffusion, linear_beta_schedule, cosine_beta_schedule, sigmoid_beta_schedule
from torchvision.utils import save_image

import argparse


def parse_args():
    parser = argparse.ArgumentParser(description='Train a neural network to diffuse images')
    parser.add_argument('--batch_size', type=int, default=64, help='input batch size for training (default: 64)')
    parser.add_argument('--timesteps', type=int, default=100, help='number of timesteps for diffusion model (default: 100)')
    parser.add_argument('--epochs', type=int, default=5, help='number of epochs to train (default: 5)')
    parser.add_argument('--lr', type=float, default=0.003, help='learning rate (default: 0.003)')
    parser.add_argument('--schedule', type=str, default="linear",
                        choices=["linear", "cosine", "sigmoid"],
                        help="beta schedule type")

    # parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', action='store_true', default=False, help='disables CUDA training')
    # parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')
    parser.add_argument('--log_interval', type=int, default=100, help='how many batches to wait before logging training status')
    parser.add_argument('--save_model', action='store_true', default=False, help='For Saving the current Model')
    parser.add_argument('--run_name', type=str, default="DDPM")
    parser.add_argument('--dry_run', action='store_true', default=False, help='quickly check a single pass')
    return parser.parse_args()


def sample_and_save_images(n_images, diffusor, model, device, store_path,
                           image_size=32, channels=3, num_classes=10,
                           guidance_ws=(0.0, 1.5, 3.0, 5.0)):
    """
    Saves:
      - unconditional samples (w=0)
      - conditional samples for each class for different guidance scales
    """
    Path(store_path).mkdir(parents=True, exist_ok=True)
    model.eval()

    # 1) Unconditional samples
    with torch.no_grad():
        samples = diffusor.sample(model, image_size, batch_size=n_images, channels=channels, y=None, guidance_w=0.0)
        samples = (samples.clamp(-1, 1) + 1) / 2
        save_image(samples, os.path.join(store_path, "unconditional_w0.png"), nrow=int(n_images**0.5))

    # 2) Conditional samples: one grid per guidance_w, each row is one class
    # Make a batch with equal samples per class
    per_class = max(1, n_images // num_classes)
    total = per_class * num_classes

    labels = torch.arange(num_classes, device=device).repeat_interleave(per_class)

    for w in guidance_ws:
        with torch.no_grad():
            samples = diffusor.sample(model, image_size, batch_size=total, channels=channels, y=labels, guidance_w=w)
            samples = (samples.clamp(-1, 1) + 1) / 2
            # Arrange grid: rows = classes, cols = per_class
            save_image(samples, os.path.join(store_path, f"conditional_w{w}.png"), nrow=per_class)

    model.train()



def test(model, testloader, diffusor, device, args):
    """
    Evaluate the diffusion model on the test/validation set.
    Computes average loss to monitor model performance.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0
    timesteps = args.timesteps
    
    with torch.no_grad():
        for images, labels in testloader:
            images = images.to(device)
            labels = labels.to(device)
            
            # Sample random timesteps for each image
            t = torch.randint(0, timesteps, (len(images),), device=device).long()
            
            # Compute loss (same as training, but no backprop)
            loss = diffusor.p_losses(model, images, t, y=labels, loss_type="l2")
            
            total_loss += loss.item()
            n_batches += 1
            
            if args.dry_run:
                break
    
    avg_loss = total_loss / max(n_batches, 1)
    print(f"Test/Validation Loss: {avg_loss:.6f}")
    
    model.train()
    return avg_loss


def train(model, trainloader, optimizer, diffusor, epoch, device, args):
    timesteps = args.timesteps
    pbar = tqdm(trainloader)

    total_loss = 0.0
    n_steps = 0

    for step, (images, labels) in enumerate(pbar):
        images = images.to(device)
        optimizer.zero_grad()

        t = torch.randint(0, timesteps, (len(images),), device=device).long()
        labels = labels.to(device)
        loss = diffusor.p_losses(model, images, t, y=labels, loss_type="l2")
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_steps += 1

        if step % args.log_interval == 0:
            print(f"Train Epoch: {epoch} [{step * len(images)}/{len(trainloader.dataset)}] Loss: {loss.item():.6f}")

        if args.dry_run:
            break

    return total_loss / max(n_steps, 1)





def run(args):
    timesteps = args.timesteps
    image_size = 32  # TODO (2.5): Adapt to new dataset
    channels = 3
    epochs = args.epochs
    batch_size = args.batch_size
    device = "cuda" if not args.no_cuda and torch.cuda.is_available() else "cpu"

    model = Unet(
        dim=image_size,
        channels=channels,
        dim_mults=(1, 2, 4,),
        class_free_guidance=True,
        p_uncond=0.1,
        num_classes=10,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr)

    # pick beta schedule
    if args.schedule == "linear":
        my_scheduler = lambda x: linear_beta_schedule(0.0001, 0.02, x)
    elif args.schedule == "cosine":
        my_scheduler = lambda x: cosine_beta_schedule(x)
    elif args.schedule == "sigmoid":
        my_scheduler = lambda x: sigmoid_beta_schedule(0.0001, 0.02, x)
    else:
        raise ValueError("Unknown schedule")

    diffusor = Diffusion(timesteps, my_scheduler, image_size, device)

    # define image transformations (e.g. using torchvision)
    transform = Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), # scale data into [0,1]
        transforms.Lambda(lambda t: (t * 2) - 1) # scale data into [-1,1]
    ])

    reverse_transform = Compose([
        Lambda(lambda t: (t.clamp(-1, 1) + 1) / 2), # scale data into [0,1]
        Lambda(lambda t: t.permute(1, 2, 0)),  # CHW -> HWC
        Lambda(lambda t: t * 255.),
        Lambda(lambda t: t.numpy().astype(np.uint8)),
        ToPILImage(),
    ])
    data_root = os.path.join(os.path.dirname(__file__), "data")

    dataset = datasets.CIFAR10(data_root, download=True, train=True, transform=transform)
    testset = datasets.CIFAR10(data_root, download=True, train=False, transform=transform)

    trainset, valset = torch.utils.data.random_split(
        dataset,
        [int(len(dataset) * 0.9), len(dataset) - int(len(dataset) * 0.9)]
    )
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(valset, batch_size=batch_size, shuffle=False)

    testloader = DataLoader(testset, batch_size=int(batch_size / 2), shuffle=True)

    # --- logging ---
    os.makedirs("logs", exist_ok=True)
    log_path = f"logs/loss_{args.schedule}.txt"
    if os.path.exists(log_path):
        os.remove(log_path)

    # --- training loop ---
    for epoch in range(epochs):
        avg_loss = train(model, trainloader, optimizer, diffusor, epoch, device, args)

        with open(log_path, "a") as f:
            f.write(f"{epoch}\t{avg_loss}\n")

        test(model, valloader, diffusor, device, args)

    # final test
    test(model, testloader, diffusor, device, args)

    save_path = os.path.join(os.path.dirname(__file__), "generated")
    n_images = 100  # nice grid (10 classes x 10 each)
    sample_and_save_images(n_images, diffusor, model, device, save_path,
                           image_size=image_size, channels=channels, num_classes=10)
    # save model
    save_dir = os.path.join(os.path.dirname(__file__), "models", args.run_name)
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "ckpt.pt"))


if __name__ == '__main__':
    args = parse_args()
    # TODO (2.2): Add visualization capabilities
    run(args)
