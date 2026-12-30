import os, json, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")                 
import matplotlib.pyplot as plt


# Bloco 1 - Bibliotecas e configuração

def get_project_dir():
    try:
        here = os.path.dirname(os.path.abspath(__file__))
    except NameError:       
        here = None
    if here and os.path.isdir(os.path.join(here, "data")):
        return here
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        return "/content/drive/MyDrive/Projeto5_CNN"
    except ImportError:        
        return here or os.getcwd()

PROJECT_DIR = get_project_dir()
DIRS = {name: os.path.join(PROJECT_DIR, name)
        for name in ["data", "results", "checkpoints", "figures"]}
for d in DIRS.values():
    os.makedirs(d, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


torch.backends.cudnn.benchmark = True

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

SEED = 42
set_seed(SEED)

print("Pasta do projeto:", PROJECT_DIR)
print("PyTorch:", torch.__version__)
print("Dispositivo:", DEVICE, "|", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "sem GPU")


# Bloco 2 - Carregamento do dataset

from torchvision import datasets

CLASSES = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]

def load_kmnist(root):
    train = datasets.KMNIST(root=root, train=True,  download=True)
    test  = datasets.KMNIST(root=root, train=False, download=True)
    return train.data, train.targets, test.data, test.targets

X_full, y_full, X_test_raw, y_test = load_kmnist(DIRS["data"])
print()
print("Treino oficial:", tuple(X_full.shape), "| Teste oficial:", tuple(X_test_raw.shape))


# Bloco 3 - Partição e normalização

from sklearn.model_selection import train_test_split

idx_tr, idx_val = train_test_split(np.arange(len(y_full)), test_size=6000,
                                   stratify=y_full.numpy(), random_state=SEED)

split_path = os.path.join(DIRS["results"], "split_indices.npz")
if os.path.exists(split_path):
    saved = np.load(split_path)
    same = np.array_equal(saved["train"], idx_tr) and np.array_equal(saved["val"], idx_val)
    print("Partição igual à salva em results/:", same)
else:
    np.savez(split_path, train=idx_tr, val=idx_val)

def to_float(X):
    return X.float().div(255.0).unsqueeze(1)

X_tr_f  = to_float(X_full[idx_tr]);  y_tr  = y_full[idx_tr]
X_val_f = to_float(X_full[idx_val]); y_val = y_full[idx_val]
X_te_f  = to_float(X_test_raw)

MEAN = X_tr_f.mean().item()
STD  = X_tr_f.std().item()

X_tr  = ((X_tr_f  - MEAN) / STD).to(DEVICE); y_tr  = y_tr.to(DEVICE)
X_val = ((X_val_f - MEAN) / STD).to(DEVICE); y_val = y_val.to(DEVICE)
X_te  = ((X_te_f  - MEAN) / STD)            

print(f"Treino: {tuple(X_tr.shape)} | Validação: {tuple(X_val.shape)} | Teste: {tuple(X_te.shape)}")
print(f"Média do treino = {MEAN:.4f} | desvio = {STD:.4f}")


# Bloco 4 - Arquiteturas (6 CNNs e a MLP)

def dense_head(in_features, p_drop=0.0):
    layers = [nn.Flatten()]
    if p_drop > 0: layers.append(nn.Dropout(p_drop))
    layers += [nn.Linear(in_features, 120), nn.ReLU()]
    if p_drop > 0: layers.append(nn.Dropout(p_drop))
    layers += [nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10)]
    return nn.Sequential(*layers)

# T1
class T1_Minima(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2))   # 28x28 -> 14x14
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(16 * 14 * 14, 10))
    def forward(self, x):
        return self.classifier(self.features(x))

# T2 
# A T3 é esta mesma classe com mais filtros e dropout 0.5.
class T2_LeNet(nn.Module):
    def __init__(self, c1=6, c2=16, p_drop=0.0):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),   
            nn.Conv2d(c1, c2, 5), nn.ReLU(), nn.MaxPool2d(2))             
        self.classifier = dense_head(c2 * 5 * 5, p_drop)
    def forward(self, x):
        return self.classifier(self.features(x))

def vgg_block(c_in, c_out, bn=False):
    layers = []
    for c in (c_in, c_out):                       # 1a conv: c_in -> c_out; 2a conv: c_out -> c_out
        layers.append(nn.Conv2d(c, c_out, 3, padding=1))
        if bn: layers.append(nn.BatchNorm2d(c_out))
        layers.append(nn.ReLU())
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)

# T4 / T5 : dois blocos VGG + cabeça densa com dropout.
# A T5 é a mesma rede com BatchNorm depois de cada convolução.
class MiniVGG(nn.Module):
    def __init__(self, bn=False, p_drop=0.5):
        super().__init__()
        self.features = nn.Sequential(vgg_block(1, 32, bn), vgg_block(32, 64, bn))   # 28 -> 14 -> 7
        self.classifier = dense_head(64 * 7 * 7, p_drop)
    def forward(self, x):
        return self.classifier(self.features(x))

class ResBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1);  self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1); self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.pool = nn.MaxPool2d(2)
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + self.shortcut(x))     
        return self.pool(out)

# T6 - Mini-ResNet: a T5 com os blocos VGG trocados por blocos residuais
class MiniResNet(nn.Module):
    def __init__(self, p_drop=0.5):
        super().__init__()
        self.features = nn.Sequential(ResBlock(1, 32), ResBlock(32, 64))           # 28 -> 14 -> 7
        self.classifier = dense_head(64 * 7 * 7, p_drop)
    def forward(self, x):
        return self.classifier(self.features(x))

# MLP
class MLP(nn.Module):
    def __init__(self, hidden=(512,), p_drop=0.2):
        super().__init__()
        layers, c = [nn.Flatten()], 28 * 28
        for h in hidden:
            layers += [nn.Linear(c, h), nn.ReLU(), nn.Dropout(p_drop)]
            c = h
        layers.append(nn.Linear(c, 10))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

CNN_MODELS = {
    "T1_minima":      lambda: T1_Minima(),
    "T2_lenet":       lambda: T2_LeNet(),
    "T3_lenet_larga": lambda: T2_LeNet(c1=32, c2=64, p_drop=0.5),
    "T4_vgg":         lambda: MiniVGG(bn=False),
    "T5_vgg_bn":      lambda: MiniVGG(bn=True),
    "T6_resnet":      lambda: MiniResNet(),
}
MLP_CONFIGS = {
    "MLP_256":      (256,),
    "MLP_512":      (512,),
    "MLP_512_256":  (512, 256),
    "MLP_1024_512": (1024, 512),
}

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print()
print(f"{'modelo':<15}{'parâmetros':>12}")
for name, make in CNN_MODELS.items():
    print(f"{name:<15}{count_params(make()):>12,}")
for name, hidden in MLP_CONFIGS.items():
    print(f"{name:<15}{count_params(MLP(hidden)):>12,}")


# Bloco 5 - Treinamento

RUNS_FILE = os.path.join(DIRS["results"], "runs.jsonl")

@torch.no_grad()
def evaluate(model, X, y, batch_size=2000):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    tot_loss, hits = 0.0, 0
    for i in range(0, len(X), batch_size):
        xb = X[i:i + batch_size].to(DEVICE)
        yb = y[i:i + batch_size].to(DEVICE)
        out = model(xb)
        tot_loss += loss_fn(out, yb).item()
        hits += (out.argmax(1) == yb).sum().item()
    return tot_loss / len(X), hits / len(X)


def train_model(make_model, lr=1e-3, batch_size=128, seed=SEED,
                max_epochs=60, patience=10, verbose=True):
    set_seed(seed)                                   #seed
    model = make_model().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    g = torch.Generator(device=DEVICE); g.manual_seed(seed)   # sorteio da ordem dos lotes
    n = len(X_tr)
    best_acc, best_loss, best_epoch, best_state, wait = -1.0, None, 0, None, 0
    history, t_start = [], time.time()

    for epoch in range(1, max_epochs + 1):
        t_ep = time.time()
        model.train()                                # liga dropout e BatchNorm em modo treino
        perm = torch.randperm(n, device=DEVICE, generator=g)   # embaralha o treino
        tot_loss = torch.zeros((), device=DEVICE)
        tot_hit = torch.zeros((), device=DEVICE)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = X_tr[idx], y_tr[idx]
            out = model(xb)                          # 1) passa o lote pela rede
            loss = loss_fn(out, yb)                  # 2) mede o erro
            opt.zero_grad(set_to_none=True)          # 3) zera os gradientes antigos
            loss.backward()                          # 4) calcula os gradientes (backpropagation)
            opt.step()                               # 5) Adam atualiza os pesos
            tot_loss += loss.detach() * len(idx)
            tot_hit += (out.argmax(1) == yb).sum()
        tr_loss, tr_acc = tot_loss.item() / n, tot_hit.item() / n
        va_loss, va_acc = evaluate(model, X_val, y_val)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc, sec=time.time() - t_ep))

        if va_acc > best_acc:                    
            best_acc, best_loss, best_epoch, wait = va_acc, va_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if verbose and (epoch == 1 or epoch % 5 == 0 or wait >= patience):
            print(f"  época {epoch:2d} | treino perda {tr_loss:.4f} acc {tr_acc:.4f}"
                  f" | val perda {va_loss:.4f} acc {va_acc:.4f} | melhor {best_acc:.4f} (ép. {best_epoch})")
        if wait >= patience:
            break

    model.load_state_dict(best_state)                # restaura a melhor época
    info = dict(params=count_params(model), best_epoch=best_epoch, epochs_run=epoch,
                val_acc=best_acc, val_loss=best_loss,
                train_time_s=time.time() - t_start, history=history)
    return model, info

def load_runs():
    runs = {}
    if os.path.exists(RUNS_FILE):
        with open(RUNS_FILE) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    runs[r["run_id"]] = r
    return runs

def run_experiment(run_id, group, model_name, make_model, lr=1e-3, batch_size=128, seed=SEED):
    done = load_runs()
    if run_id in done:
        r = done[run_id]
        print(f"[já feito] {run_id}: val_acc={r['val_acc']:.4f} (época {r['best_epoch']})")
        return r
    print(f"[treinando] {run_id}")
    model, info = train_model(make_model, lr=lr, batch_size=batch_size, seed=seed)
    torch.save(model.state_dict(), os.path.join(DIRS["checkpoints"], f"{run_id}.pt"))
    r = dict(run_id=run_id, group=group, model=model_name,
             lr=lr, batch_size=batch_size, seed=seed, **info)
    with open(RUNS_FILE, "a") as f:
        print(json.dumps(r), file=f)
    print(f"[ok] {run_id}: val_acc={r['val_acc']:.4f} na época {r['best_epoch']}"
          f" de {r['epochs_run']} | {r['train_time_s'] / 60:.1f} min")
    return r


# Bloco 6 - Experimentos

print()
print("== Etapa 1: topologias ==")
etapa1 = [run_experiment(f"e1_{name}_s{SEED}", "etapa1", name, make)
          for name, make in CNN_MODELS.items()]
print(f"{'topologia':<16}{'parâmetros':>12}{'val_acc':>9}{'melhor ép.':>11}{'épocas':>8}{'min':>6}")
for r in sorted(etapa1, key=lambda r: -r["val_acc"]):
    print(f"{r['model']:<16}{r['params']:>12,}{r['val_acc']:>9.4f}{r['best_epoch']:>11}"
          f"{r['epochs_run']:>8}{r['train_time_s'] / 60:>6.1f}")


TOP2 = ["T3_lenet_larga", "T6_resnet"]

print()
print("== Ajuste da taxa de aprendizado ==")
for name in TOP2:
    for lr in [3e-4, 3e-3]:
        run_experiment(f"aj_{name}_lr{lr:g}_bs128_s{SEED}", "ajuste", name, CNN_MODELS[name], lr=lr)

print()
print("== Ajuste do lote ==")
for name in TOP2:
    run_experiment(f"aj_{name}_lr0.001_bs256_s{SEED}", "ajuste", name,
                   CNN_MODELS[name], lr=1e-3, batch_size=256)


print()
print("== Busca da MLP ==")
for name, hidden in MLP_CONFIGS.items():
    run_experiment(f"mlp_{name}_s{SEED}", "mlp", name, lambda h=hidden: MLP(h))  

print()
print("== Sementes extras ==")
SEEDS = [42, 43, 44]
BEST_MLP = "MLP_1024_512"
FINAL = {  
    "T3_lenet_larga": (CNN_MODELS["T3_lenet_larga"], "e1_T3_lenet_larga"),
    "T6_resnet":      (CNN_MODELS["T6_resnet"], "e1_T6_resnet"),
    BEST_MLP:         (lambda: MLP(MLP_CONFIGS[BEST_MLP]), f"mlp_{BEST_MLP}"),
}

def final_run_id(name, seed):
    return f"{FINAL[name][1]}_s{seed}" if seed == SEED else f"fin_{name}_s{seed}"

for name, (make, _) in FINAL.items():
    for seed in SEEDS[1:]:
        run_experiment(final_run_id(name, seed), "final", name, make, seed=seed)

runs = load_runs()
print()
print(f"{'modelo':<15}{'parâmetros':>12}{'val s42':>9}{'val s43':>9}{'val s44':>9}{'média':>9}{'desvio':>8}")
for name in FINAL:
    accs = [runs[final_run_id(name, s)]["val_acc"] for s in SEEDS]
    print(f"{name:<15}{runs[final_run_id(name, SEED)]['params']:>12,}" + "".join(f"{a:>9.4f}" for a in accs)
          + f"{np.mean(accs):>9.4f}{np.std(accs, ddof=1):>8.4f}")


# Bloco 7 - Avaliação final no teste

TEST_RESULTS_FILE = os.path.join(DIRS["results"], "test_results.json")
TEST_PREDS_FILE = os.path.join(DIRS["results"], "test_preds.npz")

@torch.no_grad()
def predict(make_model, ckpt_path, X, batch_size=2000):
    model = make_model().to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()
    preds = [model(X[i:i + batch_size].to(DEVICE)).argmax(1).cpu()
             for i in range(0, len(X), batch_size)]
    return torch.cat(preds).numpy()

y_te_np = y_test.numpy()
print()
if os.path.exists(TEST_RESULTS_FILE) and os.path.exists(TEST_PREDS_FILE):
    with open(TEST_RESULTS_FILE) as f:
        saved = json.load(f)
    test_results = saved["results"]
    print("Avaliação no teste já existe (feita em", saved["evaluated_at"] + "); lendo os resultados salvos.")
else:
    runs = load_runs()
    test_results, test_preds = {}, {}
    for name, (make, _) in FINAL.items():
        for seed in SEEDS:
            rid = final_run_id(name, seed)
            pred = predict(make, os.path.join(DIRS["checkpoints"], f"{rid}.pt"), X_te)
            test_preds[rid] = pred
            test_results[rid] = dict(model=name, seed=seed, params=runs[rid]["params"],
                                     val_acc=runs[rid]["val_acc"],
                                     test_acc=float((pred == y_te_np).mean()))
    with open(TEST_RESULTS_FILE, "w") as f:
        json.dump(dict(evaluated_at=time.strftime("%Y-%m-%d %H:%M"), results=test_results), f, indent=1)
    np.savez(TEST_PREDS_FILE, y_true=y_te_np, **test_preds)
    print("Avaliação no teste feita e salva.")

BEST_SEED = {}
print(f"{'modelo':<15}{'parâmetros':>12}{'teste s42':>10}{'teste s43':>10}{'teste s44':>10}"
      f"{'média':>9}{'desvio':>8}{'val média':>10}")
for name in FINAL:
    rs = [test_results[final_run_id(name, s)] for s in SEEDS]
    t = [r["test_acc"] for r in rs]
    v = [r["val_acc"] for r in rs]
    BEST_SEED[name] = SEEDS[int(np.argmax(v))] 
    print(f"{name:<15}{rs[0]['params']:>12,}" + "".join(f"{a:>10.4f}" for a in t)
          + f"{np.mean(t):>9.4f}{np.std(t, ddof=1):>8.4f}{np.mean(v):>10.4f}")
print("Semente com a melhor validação (usada nas matrizes de confusão):", BEST_SEED)

from sklearn.metrics import confusion_matrix

NICE = {"T3_lenet_larga": "T3 (LeNet larga)", "T6_resnet": "T6 (mini-ResNet)",
        "MLP_1024_512": "MLP [1024, 512]"}
P = np.load(TEST_PREDS_FILE)                      
y_true = P["y_true"]
RID = {name: final_run_id(name, BEST_SEED[name]) for name in FINAL}
CM = {name: confusion_matrix(y_true, P[RID[name]], labels=list(range(10))) for name in FINAL}
np.savez(os.path.join(DIRS["results"], "confusion_matrices.npz"), **CM)

def top_confusions(cm, k=5):
    off = cm.copy(); np.fill_diagonal(off, 0)
    flat = np.argsort(off.ravel())[::-1][:k]
    return [f"{CLASSES[i // 10]}->{CLASSES[i % 10]}: {off.ravel()[i]}" for i in flat]

print()
for name in FINAL:
    print(f"Maiores erros {NICE[name]}:", " | ".join(top_confusions(CM[name])))

r3 = P[RID[TOP2[0]]] == y_true
r6 = P[RID[TOP2[1]]] == y_true
print(f"Ambos acertam: {(r3 & r6).sum()} | só T3 acerta: {(r3 & ~r6).sum()}"
      f" | só T6 acerta: {(~r3 & r6).sum()} | ambos erram: {(~r3 & ~r6).sum()}")


# Bloco 8 - Figuras

def save_fig(fig, filename):
    fig.savefig(os.path.join(DIRS["figures"], filename), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Figura salva: figures/" + filename)

def fig_exemplos(X, y, n_ex=6, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    fig, axes = plt.subplots(n_ex, 10, figsize=(10, n_ex * 1.05))
    for c in range(10):
        idx = torch.where(y == c)[0]
        pick = idx[torch.randperm(len(idx), generator=g)[:n_ex]]
        for r, i in enumerate(pick):
            axes[r, c].imshow(X[i].numpy(), cmap="gray_r")
            axes[r, c].axis("off")
        axes[0, c].set_title(f"{c}: {CLASSES[c]}", fontsize=11)
    fig.tight_layout()
    save_fig(fig, "exemplos_classes.png")

def off_diag(cm):
    off = cm.copy(); np.fill_diagonal(off, 0)
    return off

def plot_cm(ax, cm, title, vmax):
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
    for i in range(10):
        for j in range(10):
            if cm[i, j] > 0:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > 0.6 * vmax else "black")
    ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES)
    ax.set_yticks(range(10)); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("classe prevista"); ax.set_ylabel("classe verdadeira")
    ax.set_title(title)

def fig_matrizes():
    vmax = max(off_diag(CM[n]).max() for n in TOP2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, name in zip(axes, TOP2):
        acc = np.trace(CM[name]) / CM[name].sum()
        plot_cm(ax, CM[name], f"{NICE[name]}: {acc:.2%}", vmax)
    fig.tight_layout()
    save_fig(fig, "matrizes_confusao_top2.png")

def fig_acuracia_parametros():
    runs = load_runs()
    cnn_pts = [(f"T{i + 1}", runs[f"e1_{n}_s{SEED}"]) for i, n in enumerate(CNN_MODELS)]
    mlp_pts = [("MLP " + "-".join(map(str, h)), runs[f"mlp_{n}_s{SEED}"]) for n, h in MLP_CONFIGS.items()]
    offset = {"T4": (8, -12), "T5": (8, -2), "T6": (8, 8)}   # afasta rótulos que ficariam sobrepostos
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for pts, marker, color, grupo in [(cnn_pts, "o", "tab:blue", "CNN"), (mlp_pts, "s", "tab:orange", "MLP")]:
        ax.scatter([r["params"] for _, r in pts], [100 * r["val_acc"] for _, r in pts],
                   marker=marker, color=color, s=50, label=grupo, zorder=3)
        for lab, r in pts:
            ax.annotate(lab, (r["params"], 100 * r["val_acc"]), textcoords="offset points",
                        xytext=offset.get(lab, (6, 4)), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("número de parâmetros (escala log)")
    ax.set_ylabel("acurácia de validação (%)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save_fig(fig, "acuracia_vs_parametros.png")

def fig_curvas():
    best = load_runs()[final_run_id("T6_resnet", BEST_SEED["T6_resnet"])]
    hist = best["history"]
    ep = [e["epoch"] for e in hist]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(ep, [e["train_loss"] for e in hist], label="treino")
    axes[0].plot(ep, [e["val_loss"] for e in hist], label="validação")
    axes[0].set_ylabel("perda (entropia cruzada)")
    axes[1].plot(ep, [100 * e["train_acc"] for e in hist], label="treino")
    axes[1].plot(ep, [100 * e["val_acc"] for e in hist], label="validação")
    axes[1].set_ylabel("acurácia (%)")
    axes[1].set_ylim(95, 100)
    for ax in axes:
        ax.axvline(best["best_epoch"], ls="--", color="gray", label=f"melhor época ({best['best_epoch']})")
        ax.set_xlabel("época")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"{NICE['T6_resnet']}, semente {BEST_SEED['T6_resnet']}")
    fig.tight_layout()
    save_fig(fig, "curvas_T6.png")

def load_t6_and_train_probs():
    t6 = CNN_MODELS["T6_resnet"]().to(DEVICE)
    t6.load_state_dict(torch.load(os.path.join(DIRS["checkpoints"], f"{RID['T6_resnet']}.pt"),
                                  map_location=DEVICE))
    t6.eval()
    with torch.no_grad():
        prob_tr = torch.cat([F.softmax(t6(X_tr[i:i + 2000]), dim=1)
                             for i in range(0, len(X_tr), 2000)]).cpu()
    return t6, prob_tr

def typical_image(c, prob_tr, X_tr_raw, y_tr_cpu):
    conf = prob_tr[:, c].clone()
    conf[y_tr_cpu != c] = -1.0                         
    return X_tr_raw[conf.argmax()].numpy()

def fig_erros(prob_tr, X_tr_raw, y_tr_cpu, n_err=5):
    pairs = [("ki", "ma"), ("su", "tsu"), ("na", "re")]
    pred_t6 = P[RID["T6_resnet"]]
    n_cols = 2 + 1 + n_err                            
    fig, axes = plt.subplots(len(pairs), n_cols, figsize=(11, 1.6 * len(pairs) + 0.3),
                             gridspec_kw={"width_ratios": [1, 1, 0.3] + [1] * n_err})
    for row, (a, b) in enumerate(pairs):
        ca, cb = CLASSES.index(a), CLASSES.index(b)
        idx = np.where((y_true == ca) & (pred_t6 == cb))[0][:n_err]
        panels = {0: (typical_image(ca, prob_tr, X_tr_raw, y_tr_cpu), f"típico de {a}", "black"),
                  1: (typical_image(cb, prob_tr, X_tr_raw, y_tr_cpu), f"típico de {b}", "black")}
        for k, i in enumerate(idx):
            panels[3 + k] = (X_test_raw[i].numpy(), f"{a} → {b}", "tab:red")
        for col in range(n_cols):
            ax = axes[row, col]
            ax.axis("off")
            if col in panels:
                img, title, color = panels[col]
                ax.imshow(img, cmap="gray_r")
                ax.set_title(title, fontsize=9, color=color)
    fig.tight_layout()
    save_fig(fig, "erros_frequentes_T6.png")

def fig_mapas(t6, prob_tr, X_tr_raw, y_tr_cpu, n_maps=8):
    c = CLASSES.index("ki")
    conf = prob_tr[:, c].clone()
    conf[y_tr_cpu != c] = -1.0
    i_img = int(conf.argmax())
    x = X_tr[i_img:i_img + 1]                         

    with torch.no_grad():
        blk1, blk2 = t6.features[0], t6.features[1]
        a1 = F.relu(blk1.bn1(blk1.conv1(x)))[0].cpu()
        a2 = blk2(blk1(x))[0].cpu()
    def top_maps(a):
        return a.mean((1, 2)).argsort(descending=True)[:n_maps].tolist()
    fig, axes = plt.subplots(2, 1 + n_maps, figsize=(12, 3.2))
    for row, (a, nome) in enumerate([(a1, "camada 1"), (a2, "bloco 2")]):
        axes[row, 0].imshow(X_tr_raw[i_img].numpy(), cmap="gray_r")
        axes[row, 0].set_title("entrada", fontsize=9)
        for k, m in enumerate(top_maps(a)):
            axes[row, k + 1].imshow(a[m].numpy(), cmap="viridis", interpolation="nearest")
            axes[row, k + 1].set_title(f"{nome} #{m}", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    save_fig(fig, "mapas_ativacao_T6.png")

def fig_acuracia_por_classe():
    models = [("T3_lenet_larga", "#9ecae1"), ("T6_resnet", "#2171b5"), (BEST_MLP, "tab:orange")]
    x = np.arange(10)
    w = 0.27                              
    fig, ax = plt.subplots(figsize=(10, 4))
    for k, (name, color) in enumerate(models):
        acc = np.array([[100 * (P[final_run_id(name, s)][y_true == c] == c).mean() for c in range(10)]
                        for s in SEEDS])           
        ax.bar(x + (k - 1) * w, acc.mean(0), width=w, color=color, label=NICE[name],
               yerr=acc.std(0, ddof=1), error_kw=dict(lw=0.8, capsize=1.5))
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES)
    ax.set_ylim(85, 100)
    ax.set_xlabel("classe")
    ax.set_ylabel("acurácia no teste (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False)
    fig.tight_layout()
    save_fig(fig, "acuracia_por_classe.png")

def fig_validacao_teste():
    models = list(FINAL)                        
    x = np.arange(len(models))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, (key, label, color) in enumerate([("val_acc", "validação", "#bdbdbd"),
                                             ("test_acc", "teste", "#525252")]):
        vals = [[100 * test_results[final_run_id(n, s)][key] for s in SEEDS] for n in models]
        means = [np.mean(v) for v in vals]
        stds = [np.std(v, ddof=1) for v in vals]
        pos = x + (k - 0.5) * w
        ax.bar(pos, means, width=w, yerr=stds, capsize=4, color=color, label=label)
        for p, v in zip(pos, vals):                  
            ax.scatter([p] * len(v), v, color="tab:red", s=12, zorder=3)
        for p, m, s in zip(pos, means, stds):       
            ax.text(p, m + s + 0.4, f"{m:.1f}", ha="center", fontsize=9)
    ax.scatter([], [], color="tab:red", s=12, label="cada semente") 
    ax.set_xticks(x)
    ax.set_xticklabels([NICE[n] for n in models])
    ax.set_ylim(90, 101)
    ax.set_ylabel("acurácia (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    save_fig(fig, "validacao_vs_teste.png")

print()
print("== Figuras ==")
fig_exemplos(X_full, y_full)
fig_matrizes()
fig_acuracia_parametros()
fig_curvas()
t6_model, prob_tr = load_t6_and_train_probs()
X_tr_raw, y_tr_cpu = X_full[idx_tr], y_tr.cpu()
fig_erros(prob_tr, X_tr_raw, y_tr_cpu)
fig_mapas(t6_model, prob_tr, X_tr_raw, y_tr_cpu)
fig_acuracia_por_classe()
fig_validacao_teste()
print()
print("Pronto.")
