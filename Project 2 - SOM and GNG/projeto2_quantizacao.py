import argparse
import json
import math
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image

# Configuracao

SEED = 42
MAX_SIDE = 256
MIN_SIDE = 100
N_ITER_PADRAO = 1_000_000

# (modelo, numero de neuronios, grid do SOM)

CONFIGS = [("SOM", 16, (4, 4)), ("SOM", 64, (8, 8)), ("SOM", 256, (16, 16)),
           ("GNG", 16, None), ("GNG", 64, None), ("GNG", 256, None)]

# Hiperparametros finais

PARAMS_SOM = dict(lr0=0.5, lr_final=0.01, sigma_final=0.15)
PARAMS_GNG = dict(eps_b=0.2, eps_n=0.006, eps_b_final=0.01, eps_n_final=0.0003,
                  age_max=50, lam=100, alpha=0.5, d=0.995)


# Dados

def carregar_e_preparar(caminho, max_side=MAX_SIDE):
    img = Image.open(caminho).convert("RGB")
    w, h = img.size
    escala = max_side / max(w, h)
    novo_w, novo_h = round(w * escala), round(h * escala)
    assert min(novo_w, novo_h) >= MIN_SIDE, f"{caminho}: lado menor < {MIN_SIDE}px"
    img = img.resize((novo_w, novo_h), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.uint8)
    pixels = arr.reshape(-1, 3).astype(np.float32) / 255.0
    return arr, pixels


def carregar_imagens(pasta):
    imagens = {}
    for arq in sorted(os.listdir(pasta)):
        nome, ext = os.path.splitext(arq)
        if ext.lower() in (".jpg", ".jpeg", ".png"):
            arr, pixels = carregar_e_preparar(os.path.join(pasta, arq))
            imagens[nome] = {"rgb": arr, "pixels": pixels}
            print(f"{nome}: {arr.shape[1]}x{arr.shape[0]} | {len(pixels)} pixels")
    if not imagens:
        raise SystemExit(f"Nenhuma imagem (.jpg/.png) encontrada em '{pasta}'.")
    return imagens


# Metricas

def dois_mais_proximos(X, W, lote=8192):
    """Para cada amostra: indices do 1o e 2o neuronios mais proximos e a
    distancia^2 ao primeiro (BMU)."""
    N = len(X)
    b1 = np.empty(N, dtype=np.int64)
    b2 = np.empty(N, dtype=np.int64)
    d1 = np.empty(N, dtype=np.float32)
    W2 = (W ** 2).sum(axis=1)
    for i in range(0, N, lote):
        xb = X[i:i + lote]
        d2 = (xb ** 2).sum(axis=1)[:, None] - 2 * xb @ W.T + W2[None, :]
        d2 = np.maximum(d2, 0)
        idx = np.argpartition(d2, 1, axis=1)[:, :2]
        dd = np.take_along_axis(d2, idx, axis=1)
        ordem = np.argsort(dd, axis=1)
        idx = np.take_along_axis(idx, ordem, axis=1)
        dd = np.take_along_axis(dd, ordem, axis=1)
        b1[i:i + lote] = idx[:, 0]
        b2[i:i + lote] = idx[:, 1]
        d1[i:i + lote] = dd[:, 0]
    return b1, b2, d1


def metricas_cor(X, W):
    _, _, d1 = dois_mais_proximos(X, W)
    qe = float(np.sqrt(d1).mean())
    mse = float(d1.mean() / 3)
    psnr = float(10 * np.log10(1.0 / mse)) if mse > 0 else float("inf")
    return {"qe": qe, "mse": mse, "psnr": psnr}


# SOM

class SOM:

    def __init__(self, linhas, colunas, seed=SEED): #coordenadas
        self.linhas, self.colunas = linhas, colunas
        self.n = linhas * colunas
        self.rng = np.random.default_rng(seed)
        ii, jj = np.meshgrid(np.arange(linhas), np.arange(colunas), indexing="ij")
        self.coords = np.stack([ii.ravel(), jj.ravel()], axis=1).astype(np.float32)
        self.pesos = None
        self.historico = []

    def treinar(self, X, n_iter=50000, lr0=0.5, lr_final=0.01,
                sigma0=None, sigma_final=0.5):
        if sigma0 is None:
            sigma0 = max(self.linhas, self.colunas) / 2
        idx = self.rng.choice(len(X), self.n, replace=False)
        self.pesos = X[idx].astype(np.float32).copy()

        X_aval = X[self.rng.choice(len(X), min(5000, len(X)), replace=False)]
        passo_hist = max(1, n_iter // 100)
        self.historico = []

        for t in range(n_iter):
            frac = t / n_iter
            lr = lr0 * (lr_final / lr0) ** frac # calcula o lr
            sigma = sigma0 * (sigma_final / sigma0) ** frac # calcula o sigma

            x = X[self.rng.integers(len(X))] # sortei um pixel
            bmu = ((self.pesos - x) ** 2).sum(axis=1).argmin() # neuronio vencedor
            dist2_grid = ((self.coords - self.coords[bmu]) ** 2).sum(axis=1) # distancia do neuronio pro bmu
            h = np.exp(-dist2_grid / (2 * sigma ** 2)) # fator de vizinhanca
            self.pesos += lr * h[:, None] * (x - self.pesos) # atualiza os pesos

            if t % passo_hist == 0:
                self.historico.append((t, metricas_cor(X_aval, self.pesos)["qe"]))
        return self

    def erro_topologico(self, X):
        """Fracao de amostras cujo 1o e 2o BMU nao sao vizinhos (8-vizinhanca)."""
        b1, b2, _ = dois_mais_proximos(X, self.pesos)
        dif = np.abs(self.coords[b1] - self.coords[b2])
        return float((dif.max(axis=1) > 1).mean())


# GNG

class GNG:

    def __init__(self, max_nodes, seed=SEED):
        self.max_nodes = max_nodes
        self.rng = np.random.default_rng(seed)
        self.pesos = None
        self.arestas = None
        self.historico = []

    def treinar(self, X, n_iter=200000, eps_b=0.2, eps_n=0.006,
                eps_b_final=None, eps_n_final=None,
                age_max=50, lam=100, alpha=0.5, d=0.995):
        M = self.max_nodes
        W = np.zeros((M, 3), dtype=np.float32)
        err = np.zeros(M, dtype=np.float32)
        ativo = np.zeros(M, dtype=bool)
        A = -np.ones((M, M), dtype=np.int32)

        # Comeca com 2 neuronios
        i0, i1 = self.rng.choice(len(X), 2, replace=False)
        W[0], W[1] = X[i0], X[i1]
        ativo[:2] = True
        A[0, 1] = A[1, 0] = 0

        eb_f = eps_b if eps_b_final is None else eps_b_final
        en_f = eps_n if eps_n_final is None else eps_n_final

        X_aval = X[self.rng.choice(len(X), min(5000, len(X)), replace=False)]
        passo_hist = max(1, n_iter // 100)
        self.historico = []

        for t in range(n_iter):
            frac = t / n_iter
            eb = eps_b * (eb_f / eps_b) ** frac # calcula o eb
            en = eps_n * (en_f / eps_n) ** frac # calcula o en

            x = X[self.rng.integers(len(X))] # sorteia um pixel

            d2 = ((W - x) ** 2).sum(axis=1)
            d2[~ativo] = np.inf
            s1, s2 = np.argpartition(d2, 1)[:2] # dois neuronios mais proximos

            err[s1] += d2[s1] #erro vencedor
            viz = np.where(A[s1] >= 0)[0] # envelhece arestas
            A[s1, viz] += 1
            A[viz, s1] += 1

            W[s1] += eb * (x - W[s1]) # move os neuronios(faotr eb)
            W[viz] += en * (x - W[viz])

            A[s1, s2] = 0 #novas arestas 
            A[s2, s1] = 0

            velhas = viz[A[s1, viz] > age_max] # tira arestas velhas
            if len(velhas) > 0:
                A[s1, velhas] = -1
                A[velhas, s1] = -1
                isolados = velhas[(A[velhas] >= 0).sum(axis=1) == 0]
                for k in isolados:
                    ativo[k] = False
                    err[k] = 0.0

            if (t + 1) % lam == 0 and ativo.sum() < M: #neuronio novo a cada lambda 
                idx = np.where(ativo)[0]
                q = idx[err[idx].argmax()]
                vq = np.where(A[q] >= 0)[0]
                if len(vq) > 0:
                    f = vq[err[vq].argmax()]
                    r = np.where(~ativo)[0][0]
                    W[r] = 0.5 * (W[q] + W[f])
                    ativo[r] = True
                    A[q, f] = A[f, q] = -1
                    A[q, r] = A[r, q] = 0
                    A[r, f] = A[f, r] = 0
                    err[q] *= alpha
                    err[f] *= alpha
                    err[r] = err[q]

            err *= d # esquecimento

            if t % passo_hist == 0:
                self.historico.append(
                    (t, metricas_cor(X_aval, W[ativo])["qe"], int(ativo.sum())))

        idx = np.where(ativo)[0]
        self.pesos = W[idx].copy()
        self.arestas = A[np.ix_(idx, idx)].copy()
        self.n_neuronios = len(idx)
        return self

    def erro_topologico(self, X):
        b1, b2, _ = dois_mais_proximos(X, self.pesos)
        return float((self.arestas[b1, b2] < 0).mean())


# Funcoes de calibracao

def testar_som(X, rotulo="", grids=((4, 4), (8, 8), (16, 16)), **params):
    linhas = []
    for (l, c) in grids:
        t0 = time.time()
        som = SOM(l, c).treinar(X, **params)
        m = metricas_cor(X, som.pesos)
        linhas.append({"config": rotulo, "grid": f"{l}x{c}", "QE": m["qe"],
                       "PSNR": m["psnr"], "TE": som.erro_topologico(X),
                       "tempo_s": time.time() - t0})
    return pd.DataFrame(linhas)


def testar_gng(X, rotulo="", tamanhos=(16, 64, 256), **params):
    linhas = []
    for n in tamanhos:
        t0 = time.time()
        gng = GNG(n).treinar(X, **params)
        m = metricas_cor(X, gng.pesos)
        linhas.append({"config": rotulo, "neuronios": gng.n_neuronios, "QE": m["qe"],
                       "PSNR": m["psnr"], "TE": gng.erro_topologico(X),
                       "arestas": int((gng.arestas >= 0).sum() // 2),
                       "tempo_s": time.time() - t0})
    return pd.DataFrame(linhas)


# Inferencia, reconstrucao e treino das 30 redes

def quantizar_imagem(pixels, W, forma):
    b1, _, _ = dois_mais_proximos(pixels, W)
    img = (np.clip(W[b1], 0, 1) * 255).round().astype(np.uint8).reshape(forma)
    return img, len(np.unique(b1))     

def treinar_uma_rede(imagens, nome, modelo, n, grid, n_iter, saida):
    id_ = f"{nome}_{modelo}_{n}"
    caminho_json = os.path.join(saida, "redes", f"{id_}.json")
    if os.path.exists(caminho_json):
        print(f"[pulando] {id_} (ja treinada)")
        return

    X = imagens[nome]["pixels"]
    forma = imagens[nome]["rgb"].shape

    t0 = time.time()
    if modelo == "SOM":
        rede = SOM(*grid).treinar(X, n_iter=n_iter, **PARAMS_SOM)
    else:
        rede = GNG(n).treinar(X, n_iter=n_iter, **PARAMS_GNG)
    dt = time.time() - t0

    m = metricas_cor(X, rede.pesos)
    te = rede.erro_topologico(X)
    img, usados = quantizar_imagem(X, rede.pesos, forma)
    Image.fromarray(img).save(os.path.join(saida, "reconstrucoes", f"{id_}.png"))

    dados = {"pesos": rede.pesos, "historico": np.array(rede.historico)}
    if modelo == "GNG":
        dados["arestas"] = rede.arestas
    np.savez_compressed(os.path.join(saida, "redes", f"{id_}.npz"), **dados)

    info = {"imagem": nome, "modelo": modelo, "neuronios": n,
            "neuronios_finais": int(len(rede.pesos)), "neuronios_usados": int(usados),
            "QE": m["qe"], "MSE": m["mse"], "PSNR": m["psnr"], "TE": te,
            "tempo_s": dt}
    if modelo == "GNG":
        info["arestas"] = int((rede.arestas >= 0).sum() // 2)
    with open(caminho_json, "w") as f:
        json.dump(info, f)

    print(f"[ok] {id_}: QE={m['qe']:.4f} PSNR={m['psnr']:.2f} dB "
          f"TE={te:.4f} usados={usados}/{n} ({dt:.0f}s)")


def consolidar_metricas(imagens, saida):
    linhas = []
    for nome in imagens:
        for modelo, n, _ in CONFIGS:
            with open(os.path.join(saida, "redes", f"{nome}_{modelo}_{n}.json")) as f:
                linhas.append(json.load(f))
    metricas = pd.DataFrame(linhas)
    metricas.to_csv(os.path.join(saida, "metricas.csv"), index=False)
    return metricas


# Figuras do relatorio

def _segmentos_som(pesos, l, c):
    seg = []
    for i in range(l):
        for j in range(c):
            k = i * c + j
            if j + 1 < c:
                seg.append([pesos[k], pesos[k + 1]])
            if i + 1 < l:
                seg.append([pesos[k], pesos[k + c]])
    return np.array(seg)


def _segmentos_gng(pesos, arestas):
    pares = np.argwhere(np.triu(arestas >= 0, 1))
    return np.array([[pesos[a], pesos[b]] for a, b in pares])


def fig_imagens_scatter(imagens, pasta):
    nomes = list(imagens)
    fig = plt.figure(figsize=(9, 3 * len(nomes)))
    gs = fig.add_gridspec(len(nomes), 2, width_ratios=[1, 1.3], hspace=0.12, wspace=0.02)
    for i, nome in enumerate(nomes):
        d = imagens[nome]
        ax = fig.add_subplot(gs[i, 0])
        ax.imshow(d["rgb"])
        ax.axis("off")
        ax.set_title(nome, fontsize=11, loc="left")
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(d["pixels"]), size=min(8000, len(d["pixels"])), replace=False)
        a = d["pixels"][idx]
        ax3 = fig.add_subplot(gs[i, 1], projection="3d")
        ax3.scatter(a[:, 0], a[:, 1], a[:, 2], c=a, s=3, alpha=0.6)
        ax3.set_xlim(0, 1); ax3.set_ylim(0, 1); ax3.set_zlim(0, 1)
        ax3.set_xlabel("R", fontsize=8, labelpad=-4)
        ax3.set_ylabel("G", fontsize=8, labelpad=-4)
        ax3.set_zlabel("B", fontsize=8, labelpad=-4)
        ax3.tick_params(labelsize=7, pad=-2)
    fig.savefig(os.path.join(pasta, "imagens_scatter.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_convergencia(imagens, saida, pasta):
    nomes = list(imagens)
    ncols = 3
    nrows = math.ceil((len(nomes) + 1) / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(18, 4.5 * nrows))
    axs = np.atleast_2d(axs).ravel()
    cores_tam = {16: "tab:blue", 64: "tab:orange", 256: "tab:green"}
    for ax, nome in zip(axs, nomes):
        for modelo, estilo in [("SOM", "-"), ("GNG", "--")]:
            for n in (16, 64, 256):
                h = np.load(os.path.join(saida, "redes", f"{nome}_{modelo}_{n}.npz"))["historico"]
                ax.plot(h[1:, 0], h[1:, 1], estilo, color=cores_tam[n], lw=1.5,
                        label=f"{modelo} {n}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(nome, fontsize=13)
        ax.set_xlabel("Iteracao")
        ax.set_ylabel("QE (amostra de 5.000 pixels)")
        ax.grid(alpha=0.3, which="both")
    handles, labels = axs[0].get_legend_handles_labels()
    ax_leg = axs[len(nomes)]
    ax_leg.legend(handles, labels, loc="center", fontsize=12, ncol=2,
                  title="Continua = SOM, tracejada = GNG")
    for ax in axs[len(nomes):]:
        ax.axis("off")
    fig.suptitle("Convergencia do erro de quantizacao durante o treino", fontsize=15)
    plt.tight_layout()
    fig.savefig(os.path.join(pasta, "convergencia_qe.png"), dpi=150)
    plt.close(fig)


def fig_reconstrucoes_16_256(imagens, metricas, saida, pasta):
    nomes = list(imagens)
    colunas = [("Original", None, None), ("SOM 16", "SOM", 16), ("GNG 16", "GNG", 16),
               ("SOM 256", "SOM", 256), ("GNG 256", "GNG", 256)]
    larg, esq, dir_, wsp = 6.5, 0.06, 0.995, 0.03
    cw = (dir_ - esq) * larg / (5 + 4 * wsp)
    alturas = [cw * imagens[n]["rgb"].shape[0] / imagens[n]["rgb"].shape[1] for n in nomes]
    gap, topo = 0.25, 0.3
    fig_h = sum(alturas) + gap * (len(nomes) - 1) + topo + 0.05
    fig = plt.figure(figsize=(larg, fig_h))
    gs = fig.add_gridspec(len(nomes), 5, height_ratios=alturas, left=esq, right=dir_,
                          top=1 - topo / fig_h, bottom=0.05 / fig_h, wspace=wsp,
                          hspace=gap / np.mean(alturas))
    for i, nome in enumerate(nomes):
        for j, (rotulo, modelo, n) in enumerate(colunas):
            ax = fig.add_subplot(gs[i, j])
            if modelo is None:
                ax.imshow(imagens[nome]["rgb"])
            else:
                ax.imshow(np.asarray(Image.open(
                    os.path.join(saida, "reconstrucoes", f"{nome}_{modelo}_{n}.png"))))
                psnr = metricas[(metricas.imagem == nome) & (metricas.modelo == modelo) &
                                (metricas.neuronios == n)].PSNR.iloc[0]
                ax.text(0.5, -0.03, f"{psnr:.1f} dB".replace(".", ","),
                        transform=ax.transAxes, ha="center", va="top", fontsize=6)
            ax.axis("off")
            if i == 0:
                ax.set_title(rotulo, fontsize=7, pad=2)
            if j == 0:
                ax.text(-0.04, 0.5, nome, transform=ax.transAxes, rotation=90,
                        ha="right", va="center", fontsize=7)
    fig.savefig(os.path.join(pasta, "rel_reconstrucoes_16_256.png"), dpi=300,
                bbox_inches="tight")
    plt.close(fig)


def fig_paletas_16(imagens, saida, pasta):
    nomes = list(imagens)
    ratios = []
    for i in range(len(nomes)):
        ratios += [1, 1] + ([0.7] if i < len(nomes) - 1 else [])
    fig = plt.figure(figsize=(6.5, 0.2 * sum(ratios)))
    gs = fig.add_gridspec(len(ratios), 1, height_ratios=ratios, hspace=0.12,
                          left=0.16, right=0.995, top=0.995, bottom=0.005)
    lum = lambda c: 0.299 * c[:, 0] + 0.587 * c[:, 1] + 0.114 * c[:, 2]
    linha = 0
    for nome in nomes:
        for j, modelo in enumerate(["SOM", "GNG"]):
            W = np.load(os.path.join(saida, "redes", f"{nome}_{modelo}_16.npz"))["pesos"]
            cores = np.clip(W[np.argsort(lum(W))], 0, 1)
            ax = fig.add_subplot(gs[linha])
            ax.imshow(cores[None, :, :], aspect="auto", interpolation="nearest")
            ax.axis("off")
            ax.text(-0.01, 0.5, modelo, transform=ax.transAxes, ha="right",
                    va="center", fontsize=6)
            if j == 0:
                ax.text(-0.09, 0.0, nome, transform=ax.transAxes, ha="right",
                        va="center", fontsize=8)
            linha += 1
        linha += 1
    fig.savefig(os.path.join(pasta, "rel_paletas_16.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_neuronios_rgb(imagens, saida, pasta, nomes=("montanha", "neon", "splash")):
    nomes = [n for n in nomes if n in imagens] or list(imagens)[:3]
    fig = plt.figure(figsize=(6.5, 2.0 * len(nomes)))
    k = 1
    for nome in nomes:
        pixels = imagens[nome]["pixels"]
        rng = np.random.default_rng(SEED)
        fundo = pixels[rng.choice(len(pixels), min(3000, len(pixels)), replace=False)]
        for modelo, titulo in [("SOM", "SOM 8x8"), ("GNG", "GNG 64")]:
            d = np.load(os.path.join(saida, "redes", f"{nome}_{modelo}_64.npz"))
            pesos = d["pesos"]
            seg = (_segmentos_som(pesos, 8, 8) if modelo == "SOM"
                   else _segmentos_gng(pesos, d["arestas"]))
            ax = fig.add_subplot(len(nomes), 2, k, projection="3d")
            ax.scatter(fundo[:, 0], fundo[:, 1], fundo[:, 2], c=fundo, s=2, alpha=0.15)
            if len(seg) > 0:
                ax.add_collection3d(Line3DCollection(seg, colors="k", linewidths=0.4, alpha=0.5))
            ax.scatter(pesos[:, 0], pesos[:, 1], pesos[:, 2], c=np.clip(pesos, 0, 1),
                       s=12, edgecolors="k", linewidths=0.4, depthshade=False)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zlim(0, 1)
            ax.set_xlabel("R", fontsize=6, labelpad=-6)
            ax.set_ylabel("G", fontsize=6, labelpad=-6)
            ax.set_zlabel("B", fontsize=6, labelpad=-6)
            ax.tick_params(labelsize=5, pad=-3)
            ax.set_box_aspect((1, 1, 1), zoom=1.15)
            if k <= 2:
                ax.set_title(titulo, fontsize=8)
            if k % 2 == 1:
                ax.text2D(-0.02, 0.5, nome, transform=ax.transAxes, rotation=90,
                          ha="right", va="center", fontsize=8)
            k += 1
    fig.subplots_adjust(left=0.06, right=0.99, top=0.95, bottom=0.01, hspace=0.0, wspace=0.0)
    fig.savefig(os.path.join(pasta, "rel_neuronios_rgb.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def gerar_figuras(imagens, metricas, saida):
    pasta = os.path.join(saida, "figuras")
    os.makedirs(pasta, exist_ok=True)
    fig_imagens_scatter(imagens, pasta)
    fig_convergencia(imagens, saida, pasta)
    fig_reconstrucoes_16_256(imagens, metricas, saida, pasta)
    fig_paletas_16(imagens, saida, pasta)
    fig_neuronios_rgb(imagens, saida, pasta)
    print(f"Figuras salvas em {pasta}")


# Execucao

def main():
    ap = argparse.ArgumentParser(description="Quantizacao de cores com SOM e GNG")
    ap.add_argument("--imagens", default="imagens", help="pasta com as imagens (.jpg/.png)")
    ap.add_argument("--saida", default="resultados", help="pasta de saida")
    ap.add_argument("--iters", type=int, default=N_ITER_PADRAO,
                    help="iteracoes por rede (padrao: 1.000.000)")
    ap.add_argument("--sem-figuras", action="store_true", help="nao gerar as figuras")
    args = ap.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    os.makedirs(os.path.join(args.saida, "redes"), exist_ok=True)
    os.makedirs(os.path.join(args.saida, "reconstrucoes"), exist_ok=True)

    imagens = carregar_imagens(args.imagens)
    for nome in imagens:
        for modelo, n, grid in CONFIGS:
            treinar_uma_rede(imagens, nome, modelo, n, grid, args.iters, args.saida)

    metricas = consolidar_metricas(imagens, args.saida)
    print(metricas.round(4).to_string(index=False))
    if not args.sem_figuras:
        gerar_figuras(imagens, metricas, args.saida)


if __name__ == "__main__":
    main()
