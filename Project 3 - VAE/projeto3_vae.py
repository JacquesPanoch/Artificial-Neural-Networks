import os, json, time, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix

import argparse
_p = argparse.ArgumentParser()
_p.add_argument("--busca", action="store_true")
_p.add_argument("--treinar", action="store_true")
_args, _ = _p.parse_known_args()
RODAR_BUSCA = _args.busca
TREINAR_FINAIS = _args.treinar

def mostrar():
    plt.close("all")

SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Dispositivo:", device)

DIR_RES = "resultados"
for sub in ("", "modelos", "figuras"):
    os.makedirs(os.path.join(DIR_RES, sub), exist_ok=True)



CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

full_train = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transforms.ToTensor())
test_set = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transforms.ToTensor())

gen = torch.Generator().manual_seed(SEED)
train_set, val_set = random_split(full_train, [50000, 10000], generator=gen)

class GPULoader:
    def __init__(self, X, y, batch_size, shuffle):
        self.X, self.y, self.bs, self.shuffle = X, y, batch_size, shuffle
    def __len__(self):
        return (len(self.X) + self.bs - 1) // self.bs
    def __iter__(self):
        n = len(self.X)
        idx = torch.randperm(n, device=self.X.device) if self.shuffle \
              else torch.arange(n, device=self.X.device)
        for i in range(0, n, self.bs):
            b = idx[i:i + self.bs]
            yield self.X[b], self.y[b]

def para_gpu(dataset_base, indices=None):
    X = dataset_base.data if indices is None else dataset_base.data[indices]
    y = dataset_base.targets if indices is None else dataset_base.targets[indices]
    return (X.float() / 255.0).unsqueeze(1).to(device), y.to(device)

Xtr, ytr = para_gpu(full_train, train_set.indices)
Xva, yva = para_gpu(full_train, val_set.indices)
Xte, yte = para_gpu(test_set)
y_te = yte.cpu().numpy()
print("Treino:", tuple(Xtr.shape), "| Validação:", tuple(Xva.shape), "| Teste:", tuple(Xte.shape))


# Modelo


class VAE(nn.Module):
    def __init__(self, hidden_dims=(256, 128), latent_dim=2, input_dim=784):
        super().__init__()
        camadas, d = [], input_dim
        for h in hidden_dims:
            camadas += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.encoder = nn.Sequential(*camadas)
        self.fc_mu = nn.Linear(d, latent_dim)        # média
        self.fc_logvar = nn.Linear(d, latent_dim)    # log da variância
        camadas, d = [], latent_dim
        for h in reversed(hidden_dims):              # decodificador espelhado
            camadas += [nn.Linear(d, h), nn.ReLU()]
            d = h
        camadas += [nn.Linear(d, input_dim)]         # saída em logits
        self.decoder = nn.Sequential(*camadas)

    def encode(self, x):
        h = self.encoder(x.view(x.size(0), -1))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):            
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

def vae_loss(logits, x, mu, logvar, beta=1.0):
    x = x.view(x.size(0), -1)
    recon = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / x.size(0)
    kl = (-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())) / x.size(0)
    return recon + beta * kl, recon, kl


# Treino

@torch.no_grad()
def avaliar(model, loader, beta=1.0):
    model.eval()
    tot = rec = kl_ = 0.0
    n = 0
    for x, _ in loader:
        x = x.to(device)
        logits, mu, logvar = model(x)
        l, r, k = vae_loss(logits, x, mu, logvar, beta)
        b = x.size(0)
        tot += l.item() * b; rec += r.item() * b; kl_ += k.item() * b
        n += b
    return tot / n, rec / n, kl_ / n

def treinar(model, train_loader, val_loader, lr=1e-3, beta=1.0,
            max_epochs=1000, patience=50, verbose=True):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {"train": [], "val": [], "val_recon": [], "val_kl": []}
    melhor, melhor_estado, sem_melhora = float("inf"), None, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, _ in train_loader:
            x = x.to(device)
            opt.zero_grad()
            logits, mu, logvar = model(x)
            loss, _, _ = vae_loss(logits, x, mu, logvar, beta)
            loss.backward()
            opt.step()
            tot += loss.item() * x.size(0); n += x.size(0)
        tr = tot / n
        v, vr, vk = avaliar(model, val_loader, beta)
        hist["train"].append(tr); hist["val"].append(v)
        hist["val_recon"].append(vr); hist["val_kl"].append(vk)
        if v < melhor:
            melhor = v
            melhor_estado = {k: t.clone() for k, t in model.state_dict().items()}
            sem_melhora = 0
        else:
            sem_melhora += 1
        if verbose:
            print(f"Época {ep:02d} | treino {tr:7.2f} | val {v:7.2f} (rec {vr:7.2f}, KL {vk:5.2f})")
        if sem_melhora >= patience:
            if verbose: print(f"Early stopping na época {ep} (melhor val = {melhor:.2f})")
            break
    model.load_state_dict(melhor_estado)
    return hist

@torch.no_grad()
def extrair_mu(model, X, bs=1000):
    model.eval()
    return torch.cat([model.encode(X[i:i + bs])[0] for i in range(0, len(X), bs)]).cpu().numpy()

@torch.no_grad()
def kl_por_dim(model, X, bs=1000):
    model.eval()
    tot = 0
    for i in range(0, len(X), bs):
        mu, lv = model.encode(X[i:i + bs])
        tot = tot + (-0.5 * (1 + lv - mu.pow(2) - lv.exp())).sum(0)
    return (tot / len(X)).cpu().numpy()


# Busca hiperparâmetros

LOGS = {2: f"{DIR_RES}/busca_2d.jsonl", 8: f"{DIR_RES}/busca_8d.jsonl"}

def ler_log(d):
    if not os.path.exists(LOGS[d]):
        return []
    return [json.loads(l) for l in open(LOGS[d])]

def run_trial(nome, latent_dim, hidden_dims, lr, batch_size, seed=SEED,
              max_epochs=1000, patience=50):
    torch.manual_seed(seed)
    tl = GPULoader(Xtr, ytr, batch_size, shuffle=True)
    vl = GPULoader(Xva, yva, 1000, shuffle=False)
    model = VAE(hidden_dims=hidden_dims, latent_dim=latent_dim).to(device)
    t0 = time.time()
    hist = treinar(model, tl, vl, lr=lr, beta=1.0, max_epochs=max_epochs,
                   patience=patience, verbose=False)
    b = int(np.argmin(hist["val"]))
    res = dict(nome=nome, latent_dim=latent_dim, hidden_dims=list(hidden_dims),
               lr=lr, batch_size=batch_size, max_epochs=max_epochs, patience=patience,
               epocas_rodadas=len(hist["val"]), melhor_epoca=b + 1,
               train_loss=hist["train"][b], val_loss=hist["val"][b],
               val_recon=hist["val_recon"][b], val_kl=hist["val_kl"][b],
               tempo_s=round(time.time() - t0, 1))
    with open(LOGS[latent_dim], "a") as f:
        f.write(json.dumps(res) + "\n")
    torch.save(model.state_dict(), f"{DIR_RES}/modelos/{nome}.pt")
    return model, hist, res

def rodar_busca(configs):
    feitos = {r["nome"]: r for d in (2, 8) for r in ler_log(d)}
    resultados = []
    for c in configs:
        if c["nome"] in feitos:
            print("pulando (já feito):", c["nome"])
            resultados.append(feitos[c["nome"]])
            continue
        _, _, r = run_trial(**c)
        print(f"{r['nome']:<34} val {r['val_loss']:.2f} | melhor época {r['melhor_epoca']:>3}"
              f" de {r['epocas_rodadas']:>3} | {r['tempo_s'] / 60:.1f} min")
        resultados.append(r)
    return resultados

TOPOLOGIAS = [(128,), (256,), (512,), (256, 128), (512, 256), (512, 256, 128), (256, 128, 64)]
VARIACOES = [("3e-4", 3e-4, 128), ("3e-3", 3e-3, 128),
             ("1e-3", 1e-3, 64), ("1e-3", 1e-3, 256), ("1e-3", 1e-3, 512)]

def busca_hiperparametros(d):
    et1 = [dict(nome=f"{d}d_" + "-".join(map(str, h)) + "_lr1e-3_bs128",
                latent_dim=d, hidden_dims=h, lr=1e-3, batch_size=128) for h in TOPOLOGIAS]
    r1 = rodar_busca(et1)
    melhor = min(r1, key=lambda r: r["val_loss"])
    H = tuple(melhor["hidden_dims"])
    nomeH = "-".join(map(str, H))
    print(f"\n{d}D: melhor topologia da etapa 1 = {H}\n")

    et2 = [dict(nome=f"{d}d_{nomeH}_lr{s}_bs{bs}", latent_dim=d, hidden_dims=H, lr=lr, batch_size=bs)
           for s, lr, bs in VARIACOES]
    r2 = rodar_busca(et2)

    ref = [r for r in r1 if r["hidden_dims"] == list(H)]
    top3 = sorted(ref + r2, key=lambda r: r["val_loss"])[:3]
    et3 = [dict(nome=f"{r['nome']}_seed{s}", latent_dim=d, hidden_dims=H,
                lr=r["lr"], batch_size=r["batch_size"], seed=s)
           for r in top3 for s in (1, 2)]
    rodar_busca(et3)

def resumo_busca(d):
    df = pd.DataFrame(ler_log(d))
    if df.empty:
        return
    df["base"] = df.nome.str.replace(r"_seed\d+$", "", regex=True)
    df["seed"] = pd.to_numeric(df.nome.str.extract(r"_seed(\d+)$")[0]).fillna(42).astype(int)
    cols = ["nome", "hidden_dims", "lr", "batch_size", "melhor_epoca", "epocas_rodadas",
            "train_loss", "val_loss", "val_recon", "val_kl"]
    print(f"\n=== {d}D: configurações testadas (semente 42), ordenadas pela loss de validação ===")
    print(df[df.seed == 42].sort_values("val_loss")[cols].round(2).to_string(index=False))
    rep = df[df.groupby("base").nome.transform("count") > 1]
    if not rep.empty:
        print(f"\n=== {d}D: finalistas com 3 sementes (média e desvio da loss de validação) ===")
        print(rep.groupby("base").val_loss.agg(["mean", "std"]).round(2).sort_values("mean").to_string())

if RODAR_BUSCA:
    for d in (2, 8):
        busca_hiperparametros(d)
for d in (2, 8):
    resumo_busca(d)


# Modelos finais

FINAIS = {
    2: dict(base="2d_256-128-64_lr3e-4_bs128", H=(256, 128, 64), lr=3e-4, bs=128),
    8: dict(base="8d_512-256_lr3e-4_bs128",    H=(512, 256),     lr=3e-4, bs=128),
}
SEEDS = (42, 1, 2)

def nome_run(d, seed):
    b = FINAIS[d]["base"]
    return b if seed == 42 else f"{b}_seed{seed}"

def carregar(d, seed):
    m = VAE(hidden_dims=FINAIS[d]["H"], latent_dim=d).to(device)
    m.load_state_dict(torch.load(f"{DIR_RES}/modelos/{nome_run(d, seed)}.pt", map_location=device))
    m.eval()
    return m

if TREINAR_FINAIS:
    hists = {}
    for d in (2, 8):
        f = FINAIS[d]
        for s in SEEDS:
            torch.manual_seed(s)
            tl = GPULoader(Xtr, ytr, f["bs"], shuffle=True)
            vl = GPULoader(Xva, yva, 1000, shuffle=False)
            m = VAE(hidden_dims=f["H"], latent_dim=d).to(device)
            t0 = time.time()
            h = treinar(m, tl, vl, lr=f["lr"], beta=1.0, max_epochs=1000, patience=50, verbose=False)
            torch.save(m.state_dict(), f"{DIR_RES}/modelos/{nome_run(d, s)}.pt")
            print(f"{nome_run(d, s):<34} melhor val {min(h['val']):.2f} | {len(h['val'])} épocas | {(time.time() - t0) / 60:.1f} min")
            if s == 42:
                hists[d] = h
    json.dump({str(d): h for d, h in hists.items()}, open(f"{DIR_RES}/hist_final.json", "w"))
else:
    hists = {int(k): v for k, v in json.load(open(f"{DIR_RES}/hist_final.json")).items()}

modelo_2d, modelo_8d = carregar(2, 42), carregar(8, 42)
print("Modelos finais prontos.")


val_eval = GPULoader(Xva, yva, 1000, shuffle=False)
test_eval = GPULoader(Xte, yte, 1000, shuffle=False)

def avaliar_media(model, loader, n_passes=5):
    rs = []
    for k in range(n_passes):
        torch.manual_seed(1000 + k)
        rs.append(avaliar(model, loader))
    return np.mean(rs, axis=0)   

reg = {r["nome"]: r for d in (2, 8) for r in ler_log(d)}
linhas = []
for d in (2, 8):
    for s in SEEDS:
        nome = nome_run(d, s)
        m = carregar(d, s)
        val = reg[nome]["val_loss"] if nome in reg else avaliar(m, val_eval)[0]
        l, r, k = avaliar_media(m, test_eval)
        linhas.append(dict(latente=d, semente=s, val_loss=val, test_loss=l, test_recon=r, test_kl=k))
res_teste = pd.DataFrame(linhas)
print(res_teste.round(2).to_string(index=False))
print("\nMédia e desvio entre as 3 sementes:")
print(res_teste.groupby("latente")[["val_loss", "test_loss", "test_recon", "test_kl"]]
      .agg(["mean", "std"]).round(2).to_string())
res_teste.to_csv(f"{DIR_RES}/teste_final.csv", index=False)



fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for i, d in enumerate((2, 8)):
    h = hists[d]
    eps = range(1, len(h["val"]) + 1)
    b = int(np.argmin(h["val"]))
    ax = axes[i, 0]
    ax.plot(eps, h["train"], label="treino")
    ax.plot(eps, h["val"], label="validação")
    ax.axvline(b + 1, color="gray", ls="--", label=f"melhor época ({b + 1})")
    ax.set_ylim(min(h["train"]) - 2, h["val"][9] + 2)  
    ax.set_title(f"VAE {d}D: loss por imagem")
    ax.set_xlabel("Época"); ax.set_ylabel("Loss"); ax.legend()
    ax = axes[i, 1]
    ax.plot(eps, h["val_recon"], color="C0")
    ax.set_ylim(min(h["val_recon"]) - 2, h["val_recon"][9] + 2)
    ax.set_ylabel("Reconstrução (BCE)", color="C0"); ax.set_xlabel("Época")
    ax2 = ax.twinx()
    ax2.plot(eps, h["val_kl"], color="C1")
    ax2.set_ylabel("KL", color="C1")
    ax.set_title(f"VAE {d}D: termos da loss na validação")
plt.tight_layout()
plt.savefig(f"{DIR_RES}/figuras/curvas_treino.png", dpi=200)
mostrar()


# Reconstruções e imagens geradas


@torch.no_grad()
def decodificar(model, z):
    return torch.sigmoid(model.decode(z)).view(-1, 28, 28).cpu().numpy()

idx = [int(np.where(y_te == c)[0][0]) for c in range(10)]
x = Xte[idx]
orig = x.view(-1, 28, 28).cpu().numpy()
with torch.no_grad():
    rec2 = decodificar(modelo_2d, modelo_2d.encode(x)[0])
    rec8 = decodificar(modelo_8d, modelo_8d.encode(x)[0])

fig, axes = plt.subplots(3, 10, figsize=(14, 4.8))
for r, (titulo, imgs) in enumerate([("Original", orig), ("VAE 2D", rec2), ("VAE 8D", rec8)]):
    for c in range(10):
        axes[r, c].imshow(imgs[c], cmap="gray", vmin=0, vmax=1)
        axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        if r == 0:
            axes[r, c].set_title(CLASSES[c], fontsize=8)
    axes[r, 0].set_ylabel(titulo)
plt.tight_layout()
plt.savefig(f"{DIR_RES}/figuras/reconstrucoes.png", dpi=200)
mostrar()

n, lim = 15, 3.0
eixo = np.linspace(-lim, lim, n)
z = torch.tensor([[a, b] for b in eixo[::-1] for a in eixo], dtype=torch.float32, device=device)
imgs = decodificar(modelo_2d, z).reshape(n, n, 28, 28)
canvas = imgs.transpose(0, 2, 1, 3).reshape(n * 28, n * 28)
fig, ax = plt.subplots(figsize=(9, 9))
ax.imshow(canvas, cmap="gray", extent=[-lim, lim, -lim, lim])
ax.set_xlabel("$z_1$"); ax.set_ylabel("$z_2$")
ax.set_title("VAE 2D: imagens decodificadas ao percorrer o espaço latente")
plt.tight_layout()
plt.savefig(f"{DIR_RES}/figuras/grade_latente_2d.png", dpi=200)
mostrar()

torch.manual_seed(0)
z = torch.randn(60, 8, device=device)
imgs = decodificar(modelo_8d, z).reshape(6, 10, 28, 28)
canvas = imgs.transpose(0, 2, 1, 3).reshape(6 * 28, 10 * 28)
fig, ax = plt.subplots(figsize=(12, 7.5))
ax.imshow(canvas, cmap="gray"); ax.axis("off")
ax.set_title("VAE 8D: imagens geradas amostrando z ~ N(0, I)")
plt.tight_layout()
plt.savefig(f"{DIR_RES}/figuras/amostras_8d.png", dpi=200)
mostrar()


# gráfico 2D e 8D

mu2 = extrair_mu(modelo_2d, Xte)
mu8 = extrair_mu(modelo_8d, Xte)

def legenda_classes(ax, **kw):
    handles = [plt.Line2D([], [], marker="o", ls="", color=plt.cm.tab10(c), label=f"{c}: {CLASSES[c]}")
               for c in range(10)]
    ax.legend(handles=handles, title="Classe", **kw)

fig, ax = plt.subplots(figsize=(10, 8))
ax.scatter(mu2[:, 0], mu2[:, 1], c=y_te, cmap="tab10", vmin=-0.5, vmax=9.5, s=4, alpha=0.7)
legenda_classes(ax, loc="center left", bbox_to_anchor=(1.01, 0.5))
ax.set_xlabel("$z_1$ (média μ)"); ax.set_ylabel("$z_2$ (média μ)")
ax.set_title("Espaço latente 2D (médias μ do encoder, conjunto de teste)")
plt.tight_layout()
plt.savefig(f"{DIR_RES}/figuras/latente_2d.png", dpi=200, bbox_inches="tight")
mostrar()

pca = PCA(n_components=8).fit(mu8)
ratio = pca.explained_variance_ratio_
print("Variância explicada por componente:", np.round(ratio, 3))
print("Acumulada:                         ", np.round(np.cumsum(ratio), 3))
proj = pca.transform(mu8)[:, :2]

fig, ax = plt.subplots(figsize=(10, 7))
ax.scatter(proj[:, 0], proj[:, 1], c=y_te, cmap="tab10", vmin=-0.5, vmax=9.5, s=4, alpha=0.7)
legenda_classes(ax, loc="best", fontsize=8)
ax.set_xlabel(f"PC1 ({ratio[0] * 100:.1f}% da variância)")
ax.set_ylabel(f"PC2 ({ratio[1] * 100:.1f}% da variância)")
ax.set_title("Latente 8D projetado em 2D (PCA das médias μ, teste)")
plt.tight_layout()
plt.savefig(f"{DIR_RES}/figuras/pca_8d_dispersao.png", dpi=200, bbox_inches="tight")
mostrar()

fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.5, 1]})
axes[0].scatter(proj[:, 0], proj[:, 1], c=y_te, cmap="tab10", vmin=-0.5, vmax=9.5, s=4, alpha=0.7)
legenda_classes(axes[0], loc="best", fontsize=8)
axes[0].set_xlabel(f"PC1 ({ratio[0] * 100:.1f}% da variância)")
axes[0].set_ylabel(f"PC2 ({ratio[1] * 100:.1f}% da variância)")
axes[0].set_title("Latente 8D projetado em 2D (PCA das médias μ, teste)")
axes[1].bar(range(1, 9), ratio * 100, label="por componente")
axes[1].plot(range(1, 9), np.cumsum(ratio) * 100, "o-", color="C1", label="acumulada")
axes[1].set_xlabel("Componente principal"); axes[1].set_ylabel("Variância explicada (%)")
axes[1].set_title("Variância explicada pelo PCA"); axes[1].legend()
plt.tight_layout()
plt.savefig(f"{DIR_RES}/figuras/pca_8d.png", dpi=200, bbox_inches="tight")
mostrar()


# Separação classes 

y_tr = ytr.cpu().numpy()
mu2_tr = extrair_mu(modelo_2d, Xtr)
mu8_tr = extrair_mu(modelo_8d, Xtr)

pca_tr = PCA(n_components=2).fit(mu8_tr)
mu8p_tr, mu8p_te = pca_tr.transform(mu8_tr), pca_tr.transform(mu8)

conjuntos = {
    "latente 2D":           (mu2_tr, mu2),
    "latente 8D":           (mu8_tr, mu8),
    "PCA 2D do latente 8D": (mu8p_tr, mu8p_te),
    "pixels originais (784)": (Xtr.view(len(Xtr), -1).cpu().numpy(), Xte.view(len(Xte), -1).cpu().numpy()),
}

acc, pred = {}, {}
for nome, (A, B) in conjuntos.items():
    t0 = time.time()
    knn = KNeighborsClassifier(n_neighbors=15, n_jobs=-1).fit(A, y_tr)
    pred[nome] = knn.predict(B)
    acc[nome] = (pred[nome] == y_te).mean()
    print(f"{nome:<24} acurácia k-NN (k=15): {acc[nome] * 100:5.1f}%  ({time.time() - t0:.0f} s)")

rec = pd.DataFrame({n: [(pred[n][y_te == c] == c).mean() * 100 for c in range(10)] for n in pred},
                   index=CLASSES).round(1)
print("\nAcerto por classe (%):")
print(rec.to_string())

fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
for ax, n in zip(axes, ["latente 2D", "latente 8D"]):
    cm = confusion_matrix(y_te, pred[n], normalize="true") * 100
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(CLASSES, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(CLASSES, fontsize=8)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > 50 else "black")
    ax.set_xlabel("Classe prevista"); ax.set_ylabel("Classe real")
    ax.set_title(f"k-NN sobre μ ({n}): acurácia {acc[n] * 100:.1f}%")
plt.tight_layout()
plt.savefig(f"{DIR_RES}/figuras/confusao_knn.png", dpi=200, bbox_inches="tight")
mostrar()

print()
for d in (2, 8):
    for s in SEEDS:
        k = kl_por_dim(carregar(d, s), Xte)
        print(f"{d}D semente {s:>2}: KL por dim = {np.round(k, 2)} | dimensões ativas: {(k > 0.05).sum()}")

print("\nConcluído. Figuras em", f"{DIR_RES}/figuras/")
