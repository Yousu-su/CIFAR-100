import os
import csv
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==================== 配置区：每次实验只改这里 ====================
MAIN_EPOCHS = 100            
COMPARE_EPOCHS = 50         
RUN_MAIN = False           # 是否运行主实验
RUN_COMPARE = True       # 是否运行数据增强对比实验

BATCH_SIZE = 128
TEST_BATCH_SIZE = 100
LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
SEED = 42

DATA_ROOT = "./data"
OUTPUT_DIR = "./outputs"
NUM_WORKERS = 0 if os.name == "nt" else 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model():
    """适配 CIFAR-100 32x32 输入的 ResNet18。"""
    try:
        model = resnet18(weights=None)
    except TypeError:
        model = resnet18(pretrained=False)

   
    model.conv1 = nn.Conv2d(
        3, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, 100)
    return model.to(DEVICE)


def build_loaders(use_augmentation):
    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)

    if use_augmentation:
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    trainset = torchvision.datasets.CIFAR100(
        root=DATA_ROOT, train=True, download=True, transform=train_tf
    )
    testset = torchvision.datasets.CIFAR100(
        root=DATA_ROOT, train=False, download=True, transform=test_tf
    )

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=TEST_BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS
    )
    return trainloader, testloader


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Train", leave=False)
    for images, labels in pbar:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{100.0 * correct / total:.2f}%"
        })

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, 100.0 * correct / total


def save_history_csv(history, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "train_loss", "train_acc",
            "test_loss", "test_acc", "lr"
        ])
        for i in range(len(history["train_loss"])):
            writer.writerow([
                i + 1,
                history["train_loss"][i],
                history["train_acc"][i],
                history["test_loss"][i],
                history["test_acc"][i],
                history["lr"][i],
            ])


def plot_history(history, title, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["test_loss"], label="Test Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(title + " Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history["train_acc"], label="Train Acc")
    axes[1].plot(history["test_acc"], label="Test Acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title(title + " Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def run_training(use_augmentation, num_epochs, tag, save_model=False):
    print(f"\n===== 开始训练: {tag} | 增强={use_augmentation} | epochs={num_epochs} =====")
    set_seed(SEED)

    trainloader, testloader = build_loaders(use_augmentation)
    model = build_model()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), lr=LR,
        momentum=MOMENTUM, weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs
    )

    history = {
        "train_loss": [], "train_acc": [],
        "test_loss": [], "test_acc": [], "lr": []
    }
    best_acc = 0.0

    for epoch in range(num_epochs):
        tr_loss, tr_acc = train_one_epoch(
            model, trainloader, criterion, optimizer
        )
        te_loss, te_acc = evaluate(model, testloader, criterion)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["test_loss"].append(te_loss)
        history["test_acc"].append(te_acc)
        history["lr"].append(current_lr)

        if te_acc > best_acc:
            best_acc = te_acc
            if save_model:
                torch.save(
                    model.state_dict(),
                    os.path.join(OUTPUT_DIR, f"{tag}_best.pth")
                )

        print(
            f"Epoch [{epoch + 1:3d}/{num_epochs}] "
            f"LR {current_lr:.6f} | "
            f"Train Loss {tr_loss:.4f} | Train Acc {tr_acc:.2f}% | "
            f"Test Loss {te_loss:.4f} | Test Acc {te_acc:.2f}%"
        )

    if save_model:
        torch.save(
            model.state_dict(),
            os.path.join(OUTPUT_DIR, f"{tag}_final.pth")
        )

    save_history_csv(
        history, os.path.join(OUTPUT_DIR, f"{tag}_history.csv")
    )
    plot_history(
        history, tag,
        os.path.join(OUTPUT_DIR, f"{tag}_curves.png")
    )

    print(f"===== 完成: {tag} | 最佳测试准确率 = {best_acc:.2f}% =====")
    return history


def plot_compare(hist_no_aug, hist_aug):
    plt.figure(figsize=(8, 5))
    plt.plot(hist_no_aug["test_acc"], label="No Aug Test Acc")
    plt.plot(hist_aug["test_acc"], label="Aug Test Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Data Augmentation Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "compare_test_acc.png"), dpi=200
    )
    plt.close()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Device:", DEVICE)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    if RUN_MAIN:
        run_training(
            use_augmentation=True,
            num_epochs=MAIN_EPOCHS,
            tag="main_with_aug",
            save_model=True
        )

    if RUN_COMPARE:
        hist_no_aug = run_training(
            use_augmentation=False,
            num_epochs=COMPARE_EPOCHS,
            tag="compare_no_aug",
            save_model=False
        )
        hist_aug = run_training(
            use_augmentation=True,
            num_epochs=COMPARE_EPOCHS,
            tag="compare_with_aug",
            save_model=False
        )

        plot_compare(hist_no_aug, hist_aug)
        print("\n===== 数据增强对比结果 =====")
        print(
            f"无增强: 最终 Test Acc = {hist_no_aug['test_acc'][-1]:.2f}% | "
            f"最佳 Test Acc = {max(hist_no_aug['test_acc']):.2f}%"
        )
        print(
            f"基础增强: 最终 Test Acc = {hist_aug['test_acc'][-1]:.2f}% | "
            f"最佳 Test Acc = {max(hist_aug['test_acc']):.2f}%"
        )


if __name__ == "__main__":
    main()