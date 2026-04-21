"""
Node classification with GCN on Cora dataset
"""

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv

# ------------------------
# Hyperparameters
# ------------------------
HIDDEN_CHANNELS = 32
lr=0.0001
epochs = 1000
weight_decay = 5e-4
dropout_rate = 0.5
# -----------------------
# 1. Load dataset
# -----------------------
dataset = Planetoid(root='data/Cora', name='Cora')
data = dataset[0]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data = data.to(device)

# -----------------------
# fixing seed for reproducibility
# -----------------------
torch.manual_seed(99)
torch.cuda.manual_seed(99)



# -----------------------
# 2. Model definition
# -----------------------
class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout_rate=0.2):
        super().__init__()
        self.gcn1 = GCNConv(in_channels, hidden_channels)
        self.gcn2 = GCNConv(hidden_channels, out_channels)
        self.dropout_rate = dropout_rate

    def forward(self, x, edge_index):
        x = self.gcn1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = self.gcn2(x, edge_index)
        return x


model = GCN(
    in_channels=dataset.num_features,
    hidden_channels=16,
    out_channels=dataset.num_classes,
    dropout_rate=dropout_rate
).to(device)


# -----------------------
# 3. Optimizer + loss
# -----------------------
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,
    weight_decay=weight_decay
)

criterion = torch.nn.CrossEntropyLoss()


# -----------------------
# 4. Train function
# -----------------------
def train():
    model.train()
    optimizer.zero_grad()

    out = model(data.x, data.edge_index)

    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()

    return loss.item()


# -----------------------
# 5. Evaluation function
# -----------------------
def evaluate(mask):
    model.eval()

    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out.argmax(dim=1)

        loss = criterion(out[mask], data.y[mask]).item()
        acc = (pred[mask] == data.y[mask]).sum().item() / mask.sum().item()

    return loss, acc


# -----------------------
# 6. Training loop
# -----------------------
train_losses, val_losses = [], []
train_accs, val_accs = [], []

for epoch in range(1, 201):

    train_loss = train()

    train_loss_eval, train_acc = evaluate(data.train_mask)
    val_loss, val_acc = evaluate(data.val_mask)

    train_losses.append(train_loss_eval)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    if epoch % 10 == 0:
        print(
            f"Epoch {epoch:03d} | "
            f"Train Loss: {train_loss_eval:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )


# -----------------------
# 7. Final test evaluation (ONLY ONCE)
# -----------------------
test_loss, test_acc = evaluate(data.test_mask)

print("\nFinal Test Performance:")
print(f"Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}")


# -----------------------
# 8. Plot curves
# -----------------------
plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.legend()
plt.title("Loss Curve")
plt.show()

plt.figure()
plt.plot(train_accs, label="Train Accuracy")
plt.plot(val_accs, label="Val Accuracy")
plt.legend()
plt.title("Accuracy Curve")
plt.show()