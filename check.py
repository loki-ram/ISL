import torch

ckpt = torch.load("checkpoints/best_model.pt", map_location="cpu")
print("Best model was saved at epoch:", ckpt["epoch"] + 1)
print("Best validation loss:", ckpt["best_val_loss"])
