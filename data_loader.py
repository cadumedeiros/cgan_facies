# data_loader.py (Versão cGAN - com RÓTULOS)

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from scipy.ndimage import zoom
import os

# --- As "Máquinas" que criam as formas em alta resolução ---

def criar_cubo_3d(grid_size=32):
    # ... (código idêntico ao anterior)
    mundo_3d = np.zeros((grid_size, grid_size, grid_size), dtype=np.float32)
    tamanho_cubo = np.random.randint(grid_size // 2, (grid_size // 2) + 5) 
    limite = grid_size - tamanho_cubo
    x_start, y_start, z_start = np.random.randint(0, limite, size=3)
    mundo_3d[z_start:z_start+tamanho_cubo, y_start:y_start+tamanho_cubo, x_start:x_start+tamanho_cubo] = 1.0
    return mundo_3d

def criar_canais_3d(grid_size=32, num_canais_min=1, num_canais_max=3, espessura_min=2, espessura_max=5):
    """
    Gera um grid 3D com 'canais' sinuosos (random walk).
    Representa a CLASSE 1: Fácies de Canal
    """
    grid = np.zeros((grid_size, grid_size, grid_size), dtype=np.float32)
    
    num_canais = np.random.randint(num_canais_min, num_canais_max + 1)
    
    for _ in range(num_canais):
        # Define a espessura do canal (raio)
        espessura = np.random.randint(espessura_min, espessura_max + 1)
        r = espessura // 2
        if r == 0: r = 1 # Garante espessura mínima
            
        # Ponto inicial aleatório (x, y) no 'fundo' do grid (z=0)
        x = np.random.randint(r, grid_size - r)
        y = np.random.randint(r, grid_size - r)
        
        # Propaga o canal ao longo do eixo Z
        for z in range(grid_size):
            # "Pinta" a seção transversal do canal (um quadrado)
            x_min, x_max = max(0, x - r), min(grid_size, x + r + 1)
            y_min, y_max = max(0, y - r), min(grid_size, y + r + 1)
            
            grid[x_min:x_max, y_min:y_max, z] = 1.0
            
            # Atualiza a posição (x, y) para a próxima fatia z (Random Walk)
            passo_x = np.random.randint(-1, 2) # -1, 0, ou 1
            passo_y = np.random.randint(-1, 2) # -1, 0, ou 1
            
            # Atualiza e aplica clipagem de limites
            x = np.clip(x + passo_x, r, grid_size - 1 - r)
            y = np.clip(y + passo_y, r, grid_size - 1 - r)
            
    return grid

# --- A Nova Lógica Multi-Escala ---

def criar_amostra_multiescala(scales):
    """
    MODIFICADO: Agora também retorna o RÓTULO (0=cubo, 1=esfera).
    """
    highest_res = scales[-1]
    
    # 1. Decide aleatoriamente qual forma criar E SALVA O RÓTULO
    if np.random.rand() < 0.5:
        amostra_hr = criar_cubo_3d(highest_res)
        label = 0  # 0 para Cubo
    else:
        amostra_hr = criar_canais_3d(highest_res)
        label = 1  # 1 para Fácies de Canal

    # 2. Cria a lista para guardar as versões de todas as escalas.
    amostras_multiescala = []
    
    # 3. Gera as versões de cada escala por downsampling.
    for scale_size in scales:
        if scale_size == highest_res:
            amostras_multiescala.append(amostra_hr)
        else:
            zoom_factor = scale_size / highest_res
            amostra_lr = zoom(amostra_hr, zoom_factor, order=1)
            amostra_lr = (amostra_lr > 0.5).astype(np.float32)
            amostras_multiescala.append(amostra_lr)
            
    # Retorna a lista de amostras E O RÓTULO
    return amostras_multiescala, label

# --- A Classe Dataset e o DataLoader ---

class Dataset3DMultiEscala(Dataset):
    def __init__(self, scales=[8, 32], data_dir='pregenerated_data'):
        self.scales = scales
        self.data_dir = data_dir
        self.file_list = [f for f in os.listdir(data_dir) if f.endswith('_esc_0.npy')]
        self.num_amostras = len(self.file_list)
        print(f"Dataset encontrado. {self.num_amostras} amostras detectadas.")
        
    def __len__(self):
        return self.num_amostras

    def __getitem__(self, idx):
        lista_de_tensores = []

        for s_idx in range(len(self.scales)):
            filename = f'amostra_{idx:05d}_esc_{s_idx}.npy'
            filepath = os.path.join(self.data_dir, filename)
            amostra_numpy = np.load(filepath) # Valores 0.0 ou 1.0
            
            # NORMALIZAÇÃO: Converte [0, 1] para [-1, 1]
            amostra_normalizada = (amostra_numpy * 2.0) - 1.0
            
            tensor = torch.from_numpy(amostra_normalizada).unsqueeze(0) # <--- CORRIGIDO
            lista_de_tensores.append(tensor)
            
        # Carrega o arquivo de RÓTULO correspondente
        label_filename = f'amostra_{idx:05d}_label.npy'
        label_filepath = os.path.join(self.data_dir, label_filename)
        label_numpy = np.load(label_filepath)
        
        # Converte o rótulo para um Tensor (Long é padrão para rótulos/classes)
        label_tensor = torch.from_numpy(label_numpy).long()
            
        # Retorna a lista de tensores E o tensor de rótulo
        return lista_de_tensores, label_tensor

def get_dataloader(batch_size, scales, num_workers):
    dataset = Dataset3DMultiEscala(scales=scales) 
    dataloader = DataLoader(dataset, 
                          batch_size=batch_size, 
                          shuffle=True, 
                          num_workers=num_workers,
                          pin_memory=True) 
    return dataloader