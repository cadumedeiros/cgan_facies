# pregenerate_data.py (Versão cGAN - com RÓTULOS)

import numpy as np
import os
from data_loader import criar_amostra_multiescala
from tqdm import tqdm 
import config as cfg 

NUM_AMOSTRAS = 20000
OUTPUT_DIR = 'pregenerated_data'

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Gerando {NUM_AMOSTRAS} amostras (com rótulos) em {OUTPUT_DIR}...")

for i in tqdm(range(NUM_AMOSTRAS)):
    # 1. Gera a lista de amostras E O RÓTULO
    lista_de_amostras, label = criar_amostra_multiescala(cfg.SCALES)
    
    # 2. Salva cada amostra em um arquivo .npy separado
    for s_idx, amostra_numpy in enumerate(lista_de_amostras):
        filename = f'amostra_{i:05d}_esc_{s_idx}.npy'
        filepath = os.path.join(OUTPUT_DIR, filename)
        np.save(filepath, amostra_numpy)
        
    # 3. Salva o RÓTULO em um arquivo separado
    label_filename = f'amostra_{i:05d}_label.npy'
    label_filepath = os.path.join(OUTPUT_DIR, label_filename)
    # Salva o rótulo (0 ou 1) como um array numpy
    np.save(label_filepath, np.array(label, dtype=np.int32))

print("Pré-geração de dados (com rótulos) concluída.")