
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.utils as vutils
import numpy as np
import matplotlib.pyplot as plt
import os
import time

print("PyTorch version :", torch.__version__)
print("CUDA available  :", torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device    :", device)

if device.type == "cuda":
    print("GPU name        :", torch.cuda.get_device_name(0))
    print("VRAM (GB)       :", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))




# Data
IMAGE_SIZE   = 64    
BATCH_SIZE   = 64  

# Architecture
NZ           = 100     # Latent vector (noise) dimension
NGF          = 64      # Generator feature map base size
NDF          = 64      # Discriminator feature map base size
NC           = 1       # Number of channels (1 = grayscale for MNIST)

# Training
NUM_EPOCHS   = 50      # 50 epochs = 30-45 min on T4
LR           = 0.0001  # Learning rate (from DCGAN paper)
BETA1        = 0.5     # Adam β₁ (from DCGAN paper)
BETA2        = 0.999   # Adam β₂

# Reproducibility
MANUAL_SEED  = 42
torch.manual_seed(MANUAL_SEED)
np.random.seed(MANUAL_SEED)

# Output directory
os.makedirs("dcgan_outputs", exist_ok=True)




transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),           # 28×28 → 64×64
    transforms.CenterCrop(IMAGE_SIZE),       # Ensure exact size
    transforms.ToTensor(),                   # [0,255] → [0.0, 1.0]
    transforms.Normalize((0.5,), (0.5,)),    # [0,1] → [-1,1] (matches tanh output)
])

dataset = torchvision.datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform,
)

dataloader = torch.utils.data.DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,       # 2 workers is safe on Colab
    pin_memory=True,     # Faster CPU→GPU transfer
    drop_last=True,      # Drop incomplete last batch for stable training
)

print(f"Dataset size : {len(dataset):,} images")
print(f"Batches/epoch: {len(dataloader)}")


def weights_init(m):
    """Apply DCGAN weight initialization to Conv and BatchNorm layers."""
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)




class Generator(nn.Module):
    def __init__(self, nz, ngf, nc):
        super(Generator, self).__init__()

        self.main = nn.Sequential(
            # ── Block 1: z (nz×1×1) → ngf*8 × 4×4 ──────────────
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh(),  
        )

    def forward(self, x):
        return self.main(x)




class Discriminator(nn.Module):
    def __init__(self, nc, ndf):
        super(Discriminator, self).__init__()

        self.main = nn.Sequential(

            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),  

            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
        
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid(),   # Probability: real=1, fake=0
        )

    def forward(self, x):
        return self.main(x)


netG = Generator(NZ, NGF, NC).to(device)
netD = Discriminator(NC, NDF).to(device)


netG.apply(weights_init)
netD.apply(weights_init)

# Parameter counts
total_G = sum(p.numel() for p in netG.parameters())
total_D = sum(p.numel() for p in netD.parameters())
print(f"Generator     : {total_G:,} parameters")
print(f"Discriminator : {total_D:,} parameters")
print(f"Total VRAM est: ~{(total_G + total_D) * 4 / 1e6:.1f} MB (FP32 weights)")

criterion = nn.BCELoss()


REAL_LABEL = 0.9   
FAKE_LABEL = 0.1

# Separate optimizers for G and D (standard GAN practice)
optimizerD = optim.Adam(netD.parameters(), lr=LR, betas=(BETA1, BETA2))
optimizerG = optim.Adam(netG.parameters(), lr=LR, betas=(BETA1, BETA2))

# Fixed noise for visualizing generator progress across epochs
fixed_noise = torch.randn(64, NZ, 1, 1, device=device)



G_losses, D_losses = [], []
img_list = []   # Store generated samples every 500 iters for animation

print("\n" + "="*60)
print(" Starting DCGAN Training")
print("="*60)

iters = 0
start_time = time.time()

for epoch in range(NUM_EPOCHS):
    epoch_start = time.time()

    for i, (real_images, _) in enumerate(dataloader):

        netD.zero_grad()

        # Real images batch
        real_images = real_images.to(device)
        b_size = real_images.size(0)
        label_real = torch.full((b_size,), REAL_LABEL, dtype=torch.float, device=device)

        output_real = netD(real_images).view(-1)          
        loss_D_real = criterion(output_real, label_real)   # Should be close to 1
        loss_D_real.backward()
        D_x = output_real.mean().item()                    # Avg D score on real (want ~0.9)


        noise = torch.randn(b_size, NZ, 1, 1, device=device)
        fake_images = netG(noise)                     
        label_fake = torch.full((b_size,), FAKE_LABEL, dtype=torch.float, device=device)

        output_fake = netD(fake_images.detach()).view(-1)  # .detach() stops G gradients
        loss_D_fake = criterion(output_fake, label_fake)   # Should be close to 0
        loss_D_fake.backward()
        D_G_z1 = output_fake.mean().item()                 # Avg D score on fake (want ~0)

        loss_D = loss_D_real + loss_D_fake                 # Total discriminator loss
        optimizerD.step()

        netG.zero_grad()

        # G wants D to classify fakes as REAL (label = 1)
        label_for_G = torch.full((b_size,), REAL_LABEL, dtype=torch.float, device=device)
        output_for_G = netD(fake_images).view(-1)          # Re-run D on same fake images
        loss_G = criterion(output_for_G, label_for_G)      # G's loss: fool D
        loss_G.backward()
        D_G_z2 = output_for_G.mean().item()               # Avg D score after G update

        optimizerG.step()

        G_losses.append(loss_G.item())
        D_losses.append(loss_D.item())

        # Print every 100 batches
        if i % 100 == 0:
            print(
                f"[{epoch+1:2d}/{NUM_EPOCHS}][{i:3d}/{len(dataloader)}]  "
                f"Loss_D: {loss_D.item():.4f}  Loss_G: {loss_G.item():.4f}  "
                f"D(x): {D_x:.4f}  D(G(z)): {D_G_z1:.4f}/{D_G_z2:.4f}"
            )

        # Save sample every 500 iterations
        if iters % 500 == 0 or (epoch == NUM_EPOCHS - 1 and i == len(dataloader) - 1):
            with torch.no_grad():
                fake_sample = netG(fixed_noise).detach().cpu()
            img_list.append(vutils.make_grid(fake_sample, padding=2, normalize=True))

        iters += 1

    # Epoch summary
    epoch_time = time.time() - epoch_start
    eta = epoch_time * (NUM_EPOCHS - epoch - 1)
    print(f"\n  Epoch {epoch+1} done in {epoch_time:.0f}s | ETA: {eta/60:.1f} min\n")

total_time = time.time() - start_time
print(f"\nTraining complete! Total time: {total_time/60:.1f} minutes")

torch.save(netG.state_dict(), "dcgan_outputs/generator.pth")
torch.save(netD.state_dict(), "dcgan_outputs/discriminator.pth")
print("Models saved to dcgan_outputs/")

plt.figure(figsize=(10, 5))
plt.title("Generator and Discriminator Loss During Training")
plt.plot(G_losses, label="Generator",     alpha=0.7)
plt.plot(D_losses, label="Discriminator", alpha=0.7)
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("dcgan_outputs/training_loss.png", dpi=150)
plt.show()
print("Loss plot saved.")


with torch.no_grad():
    final_fake = netG(fixed_noise).detach().cpu()

fig, ax = plt.subplots(figsize=(10, 10))
ax.axis("off")
ax.set_title("Generated MNIST Digits (64 samples)", fontsize=16, pad=12)
grid = vutils.make_grid(final_fake, nrow=8, padding=3, normalize=True)
ax.imshow(grid.permute(1, 2, 0).numpy(), cmap="gray")
plt.tight_layout()
plt.savefig("dcgan_outputs/generated_digits_64.png", dpi=200, bbox_inches="tight")
plt.show()
print("Generated samples saved.")


noise_10 = torch.randn(10, NZ, 1, 1, device=device)
with torch.no_grad():
    ten_digits = netG(noise_10).detach().cpu()

fig, axes = plt.subplots(1, 10, figsize=(20, 3))
fig.suptitle("10 Generated Handwritten Digits (DCGAN)", fontsize=14)
for idx, ax in enumerate(axes):
    img = ten_digits[idx].squeeze().numpy()
    img = (img + 1) / 2           # Denormalize [-1,1] → [0,1]
    ax.imshow(img, cmap="gray")
    ax.axis("off")
    ax.set_title(f"#{idx+1}", fontsize=9)
plt.tight_layout()
plt.savefig("dcgan_outputs/generated_10_digits.png", dpi=200, bbox_inches="tight")
plt.show()
print("10 digit samples saved.")


print("\nGenerating training progression grid...")
fig = plt.figure(figsize=(8, 8))
plt.axis("off")
ims = [[plt.imshow(img.permute(1, 2, 0).numpy(), animated=True, cmap="gray")]
       for img in img_list]
from matplotlib.animation import ArtistAnimation
ani = ArtistAnimation(fig, ims, interval=1000, repeat_delay=1000, blit=True)
ani.save("dcgan_outputs/training_progression.gif", writer="pillow", fps=1)
plt.close()
print("Training progression GIF saved to dcgan_outputs/training_progression.gif")



def lerp(a, b, t):
    """Linear interpolation between vectors a and b."""
    return a + t * (b - a)

z1 = torch.randn(1, NZ, 1, 1, device=device)
z2 = torch.randn(1, NZ, 1, 1, device=device)
steps = 10

interp_images = []
with torch.no_grad():
    for t in np.linspace(0, 1, steps):
        z_interp = lerp(z1, z2, float(t))
        img = netG(z_interp).detach().cpu().squeeze()
        interp_images.append(img)

fig, axes = plt.subplots(1, steps, figsize=(20, 2.5))
fig.suptitle("Latent Space Interpolation (z₁ → z₂)", fontsize=12)
for ax, img in zip(axes, interp_images):
    img_np = (img.numpy() + 1) / 2     # Denormalize
    ax.imshow(img_np, cmap="gray")
    ax.axis("off")
plt.tight_layout()
plt.savefig("dcgan_outputs/latent_interpolation.png", dpi=200, bbox_inches="tight")
plt.show()
print("Latent interpolation saved.")

print("\n" + "="*60)
print("  DCGAN Training Summary")
print("="*60)
print(f"  Epochs trained    : {NUM_EPOCHS}")
print(f"  Images per epoch  : {len(dataset):,}")
print(f"  Total iterations  : {iters:,}")
print(f"  Final G loss      : {G_losses[-1]:.4f}")
print(f"  Final D loss      : {D_losses[-1]:.4f}")
print(f"  Training time     : {total_time/60:.1f} min")
print(f"\n  Saved files in dcgan_outputs/:")
print(f"    generator.pth               — Generator weights")
print(f"    discriminator.pth           — Discriminator weights")
print(f"    training_loss.png           — G/D loss curves")
print(f"    generated_digits_64.png     — 64-sample grid")
print(f"    generated_10_digits.png     — 10 individual digits")
print(f"    training_progression.gif    — Training evolution")
print(f"    latent_interpolation.png    — Smooth z-space walk")
print("="*60)

