import os, json, time, random, platform, urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

ARQ_DADOS = 'jena_climate_2009_2016.csv.zip'
if os.path.exists(os.path.join('data', ARQ_DADOS)):
    BASE_DIR = os.path.abspath('.')
else:
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        BASE_DIR = '/content/drive/MyDrive/RNA_Projeto4'
    except ImportError:
        BASE_DIR = os.path.abspath('.')

DIRS = {nome: os.path.join(BASE_DIR, nome)
        for nome in ['data', 'results', 'figures', 'checkpoints']}
for d in DIRS.values():
    os.makedirs(d, exist_ok=True)

CFG = {
    'seed': 42,
    'data_url': 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip',
    'data_file': os.path.join(DIRS['data'], ARQ_DADOS),
    'target': 'T (degC)',
    'k': 24,                        # prever T daqui a 24 h
    'train_years': (2009, 2014),
    'val_years':   (2015, 2015),
    'test_years':  (2016, 2016),
}
K = CFG['k']

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def salvar_figura(fig, arquivo):
    fig.tight_layout()
    fig.savefig(os.path.join(DIRS['figures'], arquivo), dpi=150)
    plt.show()
    plt.close(fig)

set_seed(CFG['seed'])
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
with open(os.path.join(DIRS['results'], 'config.json'), 'w') as f:
    json.dump(CFG, f, indent=2)

print('Python:', platform.python_version(), '| PyTorch:', torch.__version__)
print('Device:', DEVICE, '|', torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'sem GPU')
print('Pasta do projeto:', BASE_DIR)

# Carregamento do dataset

if not os.path.exists(CFG['data_file']):
    print('Baixando dataset...')
    urllib.request.urlretrieve(CFG['data_url'], CFG['data_file'])

raw = pd.read_csv(CFG['data_file'])
raw['Date Time'] = pd.to_datetime(raw['Date Time'], format='%d.%m.%Y %H:%M:%S')
raw = raw.set_index('Date Time')
print()
print('Dados brutos:', raw.shape, '|', raw.index.min(), '->', raw.index.max())
print('Timestamps duplicados:', int(raw.index.duplicated().sum()))
print('Valores -9999 no vento:', int((raw[['wv (m/s)', 'max. wv (m/s)']] == -9999).sum().sum()))


# Bloco 3 - Pré-processamento


df = raw.sort_index()
df = df[~df.index.duplicated(keep='first')].copy()          
for col in ['wv (m/s)', 'max. wv (m/s)']:
    df.loc[df[col] == -9999, col] = np.nan                  

wd_rad = np.deg2rad(df.pop('wd (deg)'))
df['Wx'] = df['wv (m/s)'] * np.cos(wd_rad)
df['Wy'] = df['wv (m/s)'] * np.sin(wd_rad)

hourly = df.resample('1h').mean()
imputado = hourly.isna().any(axis=1)                        
hourly = hourly.interpolate(method='time', limit_direction='both')

horas = hourly.index.hour.to_numpy()                       
dia_ano = hourly.index.dayofyear.to_numpy()
hourly['hora_sin'] = np.sin(2 * np.pi * horas / 24)
hourly['hora_cos'] = np.cos(2 * np.pi * horas / 24)
hourly['ano_sin'] = np.sin(2 * np.pi * dia_ano / 365.25)
hourly['ano_cos'] = np.cos(2 * np.pi * dia_ano / 365.25)

grp = (imputado != imputado.shift()).cumsum()[imputado]
tempos = imputado[imputado].index.to_series()
lacunas = pd.DataFrame({'inicio': tempos.groupby(grp.values).min().values,
                        'fim': tempos.groupby(grp.values).max().values,
                        'horas': tempos.groupby(grp.values).size().values}
                       ).sort_values('horas', ascending=False)
print()
print('Série horária:', hourly.shape, '| horas preenchidas:', int(imputado.sum()))
print(lacunas.to_string(index=False))

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(hourly.index, hourly[CFG['target']], lw=0.3, color='gray')
for nome, (a, b), cor in [('Treino', CFG['train_years'], 'tab:blue'),
                          ('Validação', CFG['val_years'], 'tab:orange'),
                          ('Teste', CFG['test_years'], 'tab:green')]:
    ax.axvspan(pd.Timestamp(f'{a}-01-01'), pd.Timestamp(f'{b + 1}-01-01'),
               color=cor, alpha=0.12, label=nome)
m = imputado.to_numpy()
ax.scatter(hourly.index[m], hourly[CFG['target']].to_numpy()[m],
           s=6, color='red', zorder=3, label='Horas preenchidas')
ax.set_title('Temperatura horária em Jena (2009-2016) e partição cronológica')
ax.set_ylabel('T (°C)')
ax.legend(loc='lower left', ncol=4)
ax.grid(alpha=0.3)
salvar_figura(fig, 'serie_particao.png')

FEATURES = list(hourly.columns)
TARGET_IDX = FEATURES.index(CFG['target'])
anos = hourly.index.year

def fatia(intervalo):
    a, b = intervalo
    sel = (anos >= a) & (anos <= b)
    return (hourly.loc[sel, FEATURES].to_numpy(dtype=np.float32),
            imputado.to_numpy()[sel], hourly.index[sel])

X_tr_raw, imp_tr, t_tr = fatia(CFG['train_years'])
X_va_raw, imp_va, t_va = fatia(CFG['val_years'])
X_te_raw, imp_te, t_te = fatia(CFG['test_years'])

media = X_tr_raw[~imp_tr].mean(axis=0)                     
desvio = X_tr_raw[~imp_tr].std(axis=0)
X_tr = (X_tr_raw - media) / desvio
X_va = (X_va_raw - media) / desvio
X_te = (X_te_raw - media) / desvio
T_MEDIA, T_DESVIO = float(media[TARGET_IDX]), float(desvio[TARGET_IDX])

with open(os.path.join(DIRS['results'], 'scaler.json'), 'w') as f:
    json.dump({'features': FEATURES, 'media': media.tolist(), 'desvio': desvio.tolist()}, f, indent=2)

print()
for nome, X, t in [('Treino', X_tr, t_tr), ('Validação', X_va, t_va), ('Teste', X_te, t_te)]:
    print(f'{nome:10s}: {len(X):6d} horas | {t.min()} -> {t.max()}')

def janelas_validas(n, imp, W, k):
    inicios = np.arange(0, n - W - k + 1)
    cs = np.concatenate([[0], np.cumsum(imp.astype(int))])
    ok = (cs[inicios + W] - cs[inicios] == 0) & (~imp[inicios + W - 1 + k])
    return inicios[ok], len(inicios)

class Janelas:
    def __init__(self, X, imp, W, k, device):
        self.W, self.k = W, k
        self.X = torch.tensor(X, device=device)
        inicios, self.n_possiveis = janelas_validas(len(X), imp, W, k)
        self.inicios = torch.tensor(inicios, device=device)
        self.offsets = torch.arange(W, device=device)
        self.y = self.X[self.inicios + W - 1 + k, TARGET_IDX] 

    def __len__(self):
        return len(self.inicios)

    def lote(self, idx):
        pos = self.inicios[idx][:, None] + self.offsets[None, :]   
        return self.X[pos], self.y[idx]                        

def metricas(y_real, y_prev):
    erro = y_real - y_prev
    mse = float(np.mean(erro ** 2))
    return {'MAE': float(np.mean(np.abs(erro))), 'MSE': mse, 'RMSE': float(np.sqrt(mse)),
            'R2': float(1 - np.sum(erro ** 2) / np.sum((y_real - y_real.mean()) ** 2))}

def para_celsius(v):
    return v.detach().cpu().numpy() * T_DESVIO + T_MEDIA

def baselines(ds):
    T = ds.X[:, TARGET_IDX]
    t_idx = ds.inicios + ds.W - 1
    pos24 = t_idx[:, None] - torch.arange(24, device=ds.X.device)[None, :]
    return para_celsius(ds.y), {'Persistência (T em t)': para_celsius(T[t_idx]),
                                'Média móvel 24 h': para_celsius(T[pos24].mean(dim=1))}

print()
for W_b in [24, 72]:
    ds_b = Janelas(X_va, imp_va, W_b, K, DEVICE)
    y_b, prevs_b = baselines(ds_b)
    tab_b = pd.DataFrame({n: metricas(y_b, p) for n, p in prevs_b.items()}).T
    tab_b.to_csv(os.path.join(DIRS['results'], f'baselines_validacao_W{W_b}.csv'))
    print(f'Baselines na validação (janelas de W = {W_b} h, {len(ds_b)} janelas):')
    print(tab_b.round(4).to_string())



# Bloco 4 - Arquitetura da rede

# LSTM muitos-para-um: lê uma janela de horas e devolve uma única temperatura (a de t + 24 h).
class LSTMPrevisor(nn.Module):
    def __init__(self, n_entradas, tam_oculto, n_camadas, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_entradas, hidden_size=tam_oculto,
                            num_layers=n_camadas, batch_first=True,
                            dropout=dropout if n_camadas > 1 else 0.0)  # dropout entre camadas
        self.drop = nn.Dropout(dropout)                                 # dropout antes da saída
        self.saida = nn.Linear(tam_oculto, 1)                           # camada de saída linear

    def forward(self, x):                      # x: (B, W, F)
        # A LSTM lê a janela hora a hora; só o estado da última hora gera a previsão.
        saidas, _ = self.lstm(x)               # (B, W, H): um estado oculto por hora
        ultimo = self.drop(saidas[:, -1, :])   # estado no instante t (última hora)
        return self.saida(ultimo).squeeze(-1)  # (B,)

# Conta os parâmetros treináveis do modelo.
def n_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


# Bloco 5 - Treinamento

CACHE_JANELAS = {}

# Monta as janelas de treino e de validação para um tamanho W e guarda para reutilizar.
def get_janelas(W):
    if W not in CACHE_JANELAS:
        CACHE_JANELAS[W] = (Janelas(X_tr, imp_tr, W, K, DEVICE), Janelas(X_va, imp_va, W, K, DEVICE))
    return CACHE_JANELAS[W]

# Uma passada completa pelo treino, em lotes embaralhados; devolve o MSE médio da época.
def treinar_uma_epoca(modelo, ds, otim, lote, clip, gerador):
    modelo.train()
    perm = torch.randperm(len(ds), generator=gerador, device=DEVICE)   # embaralha a ordem dos lotes
    soma = torch.zeros((), device=DEVICE)
    for ini in range(0, len(ds), lote):
        idx = perm[ini:ini + lote]
        xb, yb = ds.lote(idx)
        otim.zero_grad()
        perda = nn.functional.mse_loss(modelo(xb), yb)
        perda.backward()                                    # retropropagação através do tempo
        if clip:
            nn.utils.clip_grad_norm_(modelo.parameters(), clip)
        otim.step()
        soma += perda.detach() * len(idx)
    return (soma / len(ds)).item()

# Gera as previsões do modelo sem calcular gradientes, em blocos para poupar memória.
@torch.no_grad()
def prever(modelo, ds, lote=4096):
    modelo.eval()
    saidas = [modelo(ds.lote(torch.arange(i, min(i + lote, len(ds)), device=DEVICE))[0])
              for i in range(0, len(ds), lote)]
    return torch.cat(saidas)

# Treina uma configuração: mede o erro de treino e de validação a cada época, guarda os
# melhores pesos e para quando a validação não melhora por 'paciencia' épocas.
def treinar(nome, W, H, L, lr, lote, dropout=0.0, wd=0.0, clip=1.0,
            max_epocas=200, paciencia=20, seed=CFG['seed'], verbose=10):
    ckpt_path = os.path.join(DIRS['checkpoints'], f'{nome}.pt')
    ds_tr, ds_va = get_janelas(W)
    set_seed(seed)
    modelo = LSTMPrevisor(len(FEATURES), H, L, dropout).to(DEVICE)
    otim = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=wd)
    gerador = torch.Generator(device=DEVICE)
    gerador.manual_seed(seed)
    hist = {'treino': [], 'validacao': []}
    melhor = {'perda': float('inf'), 'epoca': 0, 'pesos': None}
    epoca, terminou, tempo_acum = 0, False, 0.0

    # Se já existe um checkpoint salvo, retoma de onde parou.
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        modelo.load_state_dict(ck['modelo'])
        otim.load_state_dict(ck['otim'])
        gerador.set_state(ck['gerador'])
        hist, melhor = ck['hist'], ck['melhor']
        epoca, terminou, tempo_acum = ck['epoca'], ck['terminou'], ck['tempo']
        print(f'[{nome}] retomando do checkpoint: época {epoca}, terminou = {terminou}')

    t0 = time.time()

    # Salva o estado completo do treino, para poder retomar depois de um reinício.
    def salvar():
        torch.save({'modelo': modelo.state_dict(), 'otim': otim.state_dict(),
                    'gerador': gerador.get_state(), 'hist': hist, 'melhor': melhor,
                    'epoca': epoca, 'terminou': terminou,
                    'tempo': tempo_acum + time.time() - t0}, ckpt_path)

    # Laço de épocas: treina, valida, guarda a melhor época e confere o critério de parada.
    while not terminou:
        epoca += 1
        p_tr = treinar_uma_epoca(modelo, ds_tr, otim, lote, clip, gerador)
        p_va = nn.functional.mse_loss(prever(modelo, ds_va), ds_va.y).item()
        hist['treino'].append(p_tr)
        hist['validacao'].append(p_va)
        if p_va < melhor['perda']:
            melhor = {'perda': p_va, 'epoca': epoca,
                      'pesos': {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}}
        terminou = (epoca - melhor['epoca'] >= paciencia) or (epoca >= max_epocas)
        if epoca % 5 == 0 or terminou:
            salvar()
        if verbose and (epoca == 1 or epoca % verbose == 0 or terminou):
            print(f"[{nome}] época {epoca:4d} | treino {p_tr:.4f} | val {p_va:.4f} | "
                  f"melhor {melhor['perda']:.4f} (ép. {melhor['epoca']}) | {time.time() - t0:.0f} s")

    # Volta aos pesos da melhor época e calcula as métricas na validação, em °C.
    modelo.load_state_dict(melhor['pesos'])
    y_prev, y_real = para_celsius(prever(modelo, ds_va)), para_celsius(ds_va.y)
    res = {'nome': nome, 'W': W, 'H': H, 'L': L, 'lr': lr, 'lote': lote,
           'dropout': dropout, 'wd': wd, 'clip': clip, 'params': n_parametros(modelo),
           'melhor_epoca': melhor['epoca'], 'epocas': len(hist['validacao']),
           'val_mse_pad': melhor['perda'],
           **{f'val_{m}': v for m, v in metricas(y_real, y_prev).items()},
           'tempo_s': tempo_acum + time.time() - t0}
    return modelo, hist, res


# Bloco 6 - Experimentos: busca de hiperparâmetros (só com a validação)

BUSCA_PATH = os.path.join(DIRS['results'], 'busca.jsonl')

def nome_config(c):
    s = c.get('seed', CFG['seed'])
    return (f"W{c['W']}_H{c['H']}_L{c['L']}_lr{c['lr']:g}_b{c['lote']}"
            f"_do{c.get('dropout', 0):g}_wd{c.get('wd', 0):g}"
            + ('' if s == CFG['seed'] else f'_s{s}'))

def ler_busca():
    if not os.path.exists(BUSCA_PATH):
        return {}
    with open(BUSCA_PATH) as f:
        return {r['nome']: r for r in (json.loads(l) for l in f if l.strip())}

def rodar_etapa(etapa, configs):
    """Treina cada configuração (pulando as já salvas) e devolve a tabela da etapa."""
    feitos = ler_busca()
    linhas = []
    for c in configs:
        nome = nome_config(c)
        if nome in feitos:
            print(f'[{nome}] já está em busca.jsonl, pulando')
            res = feitos[nome]
        else:
            _, _, res = treinar(nome, **c, verbose=25)
            res['etapa'] = etapa
            with open(BUSCA_PATH, 'a') as f:
                print(json.dumps(res), file=f)
        linhas.append(res)
    cols = ['nome', 'params', 'melhor_epoca', 'epocas', 'val_mse_pad',
            'val_MAE', 'val_RMSE', 'val_R2', 'tempo_s']
    tab = pd.DataFrame(linhas)[cols].sort_values('val_mse_pad').reset_index(drop=True)
    tab.to_csv(os.path.join(DIRS['results'], f'etapa_{etapa}.csv'), index=False)
    return tab

def comparar(tab, ref_cfg):
    """Diferença (%) em relação à referência; |dif| < 2% conta como empate."""
    ref = ler_busca()[nome_config(ref_cfg)]['val_mse_pad']
    tab['dif_%'] = 100 * (tab['val_mse_pad'] / ref - 1)
    tab['veredito'] = np.where(tab['dif_%'].abs() < 2, 'empate',
                               np.where(tab['dif_%'] < 0, 'melhor', 'pior'))
    return tab

def plot_etapa(titulo, arquivo, configs, rotulo, ignorar=2):
    """Curvas de treino e validação; a escala ignora as primeiras épocas."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    valores = {0: [], 1: []}
    for c in configs:
        ck = torch.load(os.path.join(DIRS['checkpoints'], nome_config(c) + '.pt'),
                        map_location='cpu', weights_only=False)
        for i, chave in enumerate(['treino', 'validacao']):
            curva = ck['hist'][chave]
            axs[i].plot(range(1, len(curva) + 1), curva, label=rotulo(c))
            valores[i] += curva[ignorar:]
    for i, titulo_painel in enumerate(['Treino', 'Validação']):
        axs[i].set_ylim(min(valores[i]) * 0.97, max(valores[i]) * 1.03)
        axs[i].set_title(titulo_painel)
        axs[i].set_xlabel('Época')
        axs[i].grid(alpha=0.3)
    axs[0].set_ylabel('MSE (escala padronizada)')
    axs[1].legend(fontsize=8)
    fig.suptitle(titulo)
    salvar_figura(fig, arquivo)

def mostrar(titulo, tab):
    print()
    print(titulo)
    print(tab.round(4).to_string())

rot_reg = lambda c: f"H={c['H']} do={c.get('dropout', 0):g} wd={c.get('wd', 0):g}"

BASE = dict(W=72, H=64, L=1, lote=256)
etapa1 = [dict(BASE, lr=lr) for lr in [3e-4, 1e-3, 3e-3]]
mostrar('Etapa 1: taxa de aprendizado', rodar_etapa('1_lr', etapa1))
plot_etapa('Etapa 1: taxa de aprendizado (W=72, H=64, 1 camada, lote 256)',
           'etapa1_lr.png', etapa1, rotulo=lambda c: f"lr = {c['lr']:g}")

BASE2 = dict(BASE, lr=3e-4)
etapa2 = [BASE2, dict(BASE2, H=32), dict(BASE2, H=16),
          dict(BASE2, dropout=0.2), dict(BASE2, dropout=0.5),
          dict(BASE2, wd=1e-4), dict(BASE2, wd=1e-3)]
mostrar('Etapa 2: capacidade e regularização', rodar_etapa('2_regularizacao', etapa2))
plot_etapa('Etapa 2: capacidade e regularização (W=72, 1 camada, lr=3e-4, lote 256)',
           'etapa2_regularizacao.png', etapa2, rot_reg)

novos2b = [dict(BASE2, wd=3e-3), dict(BASE2, wd=1e-2), dict(BASE2, wd=1e-3, dropout=0.5)]
mostrar('Etapa 2b: intensidade da regularização', rodar_etapa('2b_regularizacao', etapa2 + novos2b))
so_reg = [BASE2, dict(BASE2, wd=1e-4), dict(BASE2, wd=1e-3), dict(BASE2, dropout=0.5)] + novos2b
plot_etapa('Etapa 2b: intensidade da regularização (W=72, H=64, 1 camada, lr=3e-4)',
           'etapa2b_regularizacao.png', so_reg, rot_reg)

ESCOLHA2 = dict(BASE2, wd=1e-3)
sementes = [dict(ESCOLHA2, seed=s) for s in [42, 1, 2]]
tab_s = rodar_etapa('2c_sementes', sementes)
mostrar('Etapa 2c: mesma configuração, sementes diferentes', tab_s)
print(f"Variação relativa do MSE de validação entre sementes: "
      f"{100 * tab_s['val_mse_pad'].std() / tab_s['val_mse_pad'].mean():.1f}%")
plot_etapa('Etapa 2c: mesma configuração, sementes diferentes (W=72, H=64, wd=1e-3)',
           'etapa2c_sementes.png', sementes, rotulo=lambda c: f"semente {c.get('seed', 42)}")

etapa3 = [dict(ESCOLHA2, H=H, L=L) for H in [64, 128] for L in [1, 2]]
mostrar('Etapa 3: topologia', comparar(rodar_etapa('3_topologia', etapa3), ESCOLHA2))
plot_etapa('Etapa 3: topologia (W=72, lr=3e-4, wd=1e-3, lote 256)',
           'etapa3_topologia.png', etapa3, rotulo=lambda c: f"H={c['H']}, {c['L']} camada(s)")

ESCOLHA3 = dict(ESCOLHA2, H=64, L=1)
etapa4 = [dict(ESCOLHA3, W=W) for W in [24, 72, 168]]
tab4 = comparar(rodar_etapa('4_janela', etapa4), ESCOLHA3)
tab4['janelas_val'] = [len(get_janelas(int(n.split('_')[0][1:]))[1]) for n in tab4['nome']]
mostrar('Etapa 4: tamanho da janela', tab4)
plot_etapa('Etapa 4: tamanho da janela (H=64, 1 camada, lr=3e-4, wd=1e-3, lote 256)',
           'etapa4_janela.png', etapa4, rotulo=lambda c: f"W = {c['W']} h")

ESCOLHA4 = dict(ESCOLHA3, W=24)
etapa5 = [dict(ESCOLHA4, lote=b) for b in [64, 256, 1024]]
tab5 = comparar(rodar_etapa('5_lote', etapa5), ESCOLHA4)
n_tr24 = len(get_janelas(24)[0])
tab5['passos_por_epoca'] = [-(-n_tr24 // int(n.split('_b')[1].split('_')[0])) for n in tab5['nome']]
mostrar('Etapa 5: tamanho do lote', tab5)
plot_etapa('Etapa 5: tamanho do lote (W=24, H=64, 1 camada, lr=3e-4, wd=1e-3)',
           'etapa5_lote.png', etapa5, rotulo=lambda c: f"lote = {c['lote']}")

FINAL = dict(ESCOLHA4, lote=1024)
print()
print('Configuração final:', FINAL)
FINAL_PATH = os.path.join(DIRS['results'], 'final.jsonl')
feitos = {}
if os.path.exists(FINAL_PATH):
    with open(FINAL_PATH) as f:
        feitos = {r['nome']: r for r in (json.loads(l) for l in f if l.strip())}

modelos_finais, hists_finais, res_finais = {}, {}, []
for s in [42, 1, 2]:
    nome = f'final_s{s}'
    modelo, hist, res = treinar(nome, **FINAL, seed=s, max_epocas=300, paciencia=50, verbose=25)
    modelos_finais[s], hists_finais[s] = modelo, hist
    if nome not in feitos:
        with open(FINAL_PATH, 'a') as f:
            print(json.dumps(res), file=f)
    res_finais.append(res)
torch.save(modelos_finais[42].state_dict(), os.path.join(DIRS['checkpoints'], 'modelo_final_s42.pt'))

tab_final = pd.DataFrame(res_finais)[['nome', 'melhor_epoca', 'epocas', 'val_mse_pad',
                                      'val_MAE', 'val_RMSE', 'val_R2', 'tempo_s']]
mostrar('Modelo final na validação (3 sementes)', tab_final)

h = hists_finais[42]
melhor_ep = res_finais[0]['melhor_epoca']
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(range(1, len(h['treino']) + 1), h['treino'], color='tab:blue', label='Treino')
ax.plot(range(1, len(h['validacao']) + 1), h['validacao'], color='tab:red', label='Validação')
ax.axvline(melhor_ep, ls='--', color='gray', label=f'Melhor época ({melhor_ep})')
vals = h['treino'][2:] + h['validacao'][2:]
ax.set_ylim(min(vals) * 0.97, max(vals) * 1.03)
ax.set_xlabel('Época')
ax.set_ylabel('MSE (escala padronizada)')
sec = ax.secondary_yaxis('right', functions=(lambda v: v * T_DESVIO ** 2, lambda v: v / T_DESVIO ** 2))
sec.set_ylabel('MSE (°C²)')
ax.set_title('Convergência do modelo final (LSTM, W=24, H=64, lote 1024)')
ax.grid(alpha=0.3)
ax.legend()
salvar_figura(fig, 'final_convergencia.png')



# Bloco 7 - Avaliação final no TESTE (2016), com a configuração congelada



print()
print('=' * 60)
print('BLOCO 7 - AVALIAÇÃO NO TESTE')
print('=' * 60)
ds_te = Janelas(X_te, imp_te, FINAL['W'], K, DEVICE)
print(f'Janelas de teste: {len(ds_te)} de {ds_te.n_possiveis} possíveis')

y_real_te, prevs_te = baselines(ds_te)
prev_lstm = {s: para_celsius(prever(modelos_finais[s], ds_te)) for s in [42, 1, 2]}
previsoes = {'LSTM final (semente 42)': prev_lstm[42], **prevs_te}

tab_te = pd.DataFrame({n: metricas(y_real_te, p) for n, p in previsoes.items()}).T
tab_te['ganho_MAE_%'] = 100 * (1 - tab_te['MAE'] / tab_te.loc['Persistência (T em t)', 'MAE'])
mostrar('Teste, escala original (MAE e RMSE em °C, MSE em °C², R² sem unidade):', tab_te)

pad = lambda v: (v - T_MEDIA) / T_DESVIO
tab_te_pad = pd.DataFrame({n: metricas(pad(y_real_te), pad(p)) for n, p in previsoes.items()}).T
mostrar('Teste, escala padronizada:', tab_te_pad)

tab_sem = pd.DataFrame({f'semente {s}': metricas(y_real_te, prev_lstm[s]) for s in [42, 1, 2]}).T
mostrar('LSTM no teste por semente (°C):', tab_sem)
print(f"MAE: média {tab_sem['MAE'].mean():.3f} °C | desvio {tab_sem['MAE'].std():.3f} °C")

tab_te.to_csv(os.path.join(DIRS['results'], 'teste_metricas_celsius.csv'))
tab_te_pad.to_csv(os.path.join(DIRS['results'], 'teste_metricas_padronizada.csv'))
tab_sem.to_csv(os.path.join(DIRS['results'], 'teste_sementes.csv'))
tempo = t_te[ds_te.inicios.cpu().numpy() + FINAL['W'] - 1 + K]
np.savez(os.path.join(DIRS['results'], 'previsoes_teste.npz'),
         tempo=tempo.to_numpy(), y_real=y_real_te, lstm=prev_lstm[42],
         persistencia=prevs_te['Persistência (T em t)'], media24=prevs_te['Média móvel 24 h'])

y, p_lstm, p_pers = y_real_te, prev_lstm[42], prevs_te['Persistência (T em t)']
res_lstm, res_pers = y - p_lstm, y - p_pers

def resumo(r):
    return {'média (viés)': r.mean(), 'desvio': r.std(),
            'p5': np.percentile(r, 5), 'p95': np.percentile(r, 95),
            '|erro| < 2 °C (%)': 100 * np.mean(np.abs(r) < 2),
            '|erro| > 5 °C (%)': 100 * np.mean(np.abs(r) > 5)}

tab_res = pd.DataFrame({'LSTM': resumo(res_lstm), 'Persistência': resumo(res_pers)})
mostrar('Resíduos no teste (°C):', tab_res)
tab_mes = pd.DataFrame({
    'MAE LSTM': pd.Series(np.abs(res_lstm), index=tempo).groupby(tempo.month).mean(),
    'MAE persistência': pd.Series(np.abs(res_pers), index=tempo).groupby(tempo.month).mean()})
tab_mes['ganho_%'] = 100 * (1 - tab_mes['MAE LSTM'] / tab_mes['MAE persistência'])
tab_mes.index.name = 'mês'
mostrar('MAE por mês no teste (°C):', tab_mes)
tab_res.to_csv(os.path.join(DIRS['results'], 'teste_residuos.csv'))
tab_mes.to_csv(os.path.join(DIRS['results'], 'teste_mae_por_mes.csv'))

fig, axs = plt.subplots(2, 1, figsize=(12, 6.5))
for ax, (nome, a, b) in zip(axs, [('Inverno', '2016-01-10', '2016-01-24'),
                                  ('Verão', '2016-07-10', '2016-07-24')]):
    m = (tempo >= a) & (tempo < b)
    ax.plot(tempo[m], y[m], color='black', lw=1.3, label='Real')
    ax.plot(tempo[m], p_lstm[m], color='tab:red', lw=1.0, label='LSTM')
    ax.plot(tempo[m], p_pers[m], color='gray', lw=0.8, ls='--', label='Persistência')
    ax.set_title(f'{nome} de 2016 ({a} a {b})')
    ax.set_ylabel('T (°C)')
    ax.grid(alpha=0.3)
axs[0].legend(ncol=3, loc='upper right')
salvar_figura(fig, 'teste_serie.png')

fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(y, p_lstm, s=3, alpha=0.15, color='tab:red')
lim = [min(y.min(), p_lstm.min()) - 1, max(y.max(), p_lstm.max()) + 1]
ax.plot(lim, lim, 'k--', lw=1, label='Previsão perfeita')
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel('T real (°C)')
ax.set_ylabel('T prevista pela LSTM (°C)')
ax.set_title('Teste (2016): real x previsto')
ax.legend()
ax.grid(alpha=0.3)
salvar_figura(fig, 'teste_dispersao.png')

fig, ax = plt.subplots(figsize=(6.5, 4.5))
bins = np.linspace(-14, 14, 85)
ax.hist(res_pers, bins=bins, alpha=0.5, color='gray', label='Persistência')
ax.hist(res_lstm, bins=bins, alpha=0.6, color='tab:red', label='LSTM')
ax.axvline(0, color='black', lw=1)
ax.set_xlabel('Resíduo: real - previsto (°C)')
ax.set_ylabel('Número de janelas')
ax.set_title('Distribuição dos resíduos no teste')
ax.legend()
ax.grid(alpha=0.3)
salvar_figura(fig, 'teste_residuos_hist.png')

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(p_lstm, res_lstm, s=3, alpha=0.2, color='purple')
ax.axhline(0, color='black', ls='--', lw=1)
ax.set_xlabel('T prevista pela LSTM (°C)')
ax.set_ylabel('Resíduo (°C)')
ax.set_title('Resíduos da LSTM x valor previsto (teste)')
ax.grid(alpha=0.3)
salvar_figura(fig, 'teste_residuos_vs_previsto.png')

print()
print('Fim. Resultados em results/ e figuras em figures/.')
