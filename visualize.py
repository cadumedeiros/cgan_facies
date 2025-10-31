# visualize.py (Versão cGAN - Condicional)

import torch
import pyvista as pv
import numpy as np
import os

# Importar as nossas classes e configurações
import config as cfg
# MUDANÇA: O models.py agora espera cfg.N_CLASSES
from models import MSGAN_G

# =============================================================================
# --- CONFIGURAÇÕES DE VISUALIZAÇÃO ---
# Altere estes valores para analisar diferentes resultados.
# =============================================================================
# O número da época do modelo que você quer carregar.
EPOCH_TO_LOAD = '135' # Comece com uma época inicial

# Olhe para a sua imagem 2D e escolha qual amostra (de 0 a 63) você quer ver em 3D.
# 0-31 devem ser Cubos, 32-63 devem ser Esferas.
IDX_TO_VISUALIZE = 0

USE_FIXED_NOISE = True

# --- NOVA CONFIGURAÇÃO ---S
# (Só é usado se USE_FIXED_NOISE = False)
# 0 = Fácies Maciça (Cubo), 1 = Fácies de Canal
LABEL_TO_VISUALIZE = 0
# =============================================================================


# =============================================================================
# --- CÓDIGO PRINCIPAL ---
# =============================================================================
if __name__ == '__main__':
    # Construir o caminho para o modelo da época escolhida
    model_file = f'generator_epoch_{EPOCH_TO_LOAD}.pth'
    MODEL_PATH = os.path.join(cfg.MODELS_PATH, model_file)
    NOISE_PATH = 'fixed_noise.pt'
    LABELS_PATH = 'fixed_labels.pt' # <-- NOVO

    # Verificar se os arquivos necessários existem
    if not os.path.exists(MODEL_PATH):
        print(f"Erro: Arquivo do modelo não encontrado em '{MODEL_PATH}'")
        exit()
    if not os.path.exists(NOISE_PATH):
        print(f"Erro: Arquivo de ruído '{NOISE_PATH}' não encontrado.")
        exit()
    # <-- NOVO -->
    if USE_FIXED_NOISE and not os.path.exists(LABELS_PATH):
        print(f"Erro: Arquivo de rótulos '{LABELS_PATH}' não encontrado.")
        exit()

    # Decidir qual dispositivo usar
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 1. Carregar a equipa de Geradores (MSGAN_G) treinada
    # MUDANÇA: Passar cfg.N_CLASSES
    netG = MSGAN_G(cfg.NZ, cfg.NGF, cfg.NC, cfg.SCALES, cfg.N_CLASSES).to(device)
    
    # MUDANÇA: O train.py agora salva um state_dict "limpo".
    # O loop de limpeza de chaves foi REMOVIDO.
    state_dict = torch.load(MODEL_PATH)
    netG.load_state_dict(state_dict)
    
    netG.eval() # Colocar o modelo em modo de avaliação

    # 2. Preparar Ruído e Rótulos (TODA A LÓGICA FOI MODIFICADA)
    if USE_FIXED_NOISE:
        print(f"Carregando ruído/rótulo fixos e visualizando índice {IDX_TO_VISUALIZE}...")
        # Carrega o LOTE INTEIRO de ruídos e rótulos
        fixed_noise = torch.load(NOISE_PATH).to(device)
        fixed_labels = torch.load(LABELS_PATH).to(device)
        
        # Pega UMA amostra (batch size = 1)
        noise_input = fixed_noise[IDX_TO_VISUALIZE].unsqueeze(0)
        label_input = fixed_labels[IDX_TO_VISUALIZE].unsqueeze(0)
        print(f"Gerando objeto para a classe: {label_input.item()}")
        
    else:
        print(f"Gerando novo ruído aleatório para a classe {LABEL_TO_VISUALIZE}...")
        # Cria um novo tensor de ruído (batch size = 1)
        noise_input = torch.randn(1, cfg.NZ, 1, 1, 1, device=device)
        # Cria o tensor de rótulo (batch size = 1)
        label_input = torch.tensor([LABEL_TO_VISUALIZE], dtype=torch.long, device=device)

    # 3. Gerar a LISTA de objetos
    print("Gerando o objeto 3D condicionado...")
    with torch.no_grad():
        # MUDANÇA: Passar o noise_input E o label_input
        generated_objects_list = netG(noise_input, label_input)

    # 4. Selecionar o resultado da MAIOR escala
    highest_res_objects = generated_objects_list[-1].detach().cpu()
    
    # 5. Escolher a amostra
    # Como nosso batch size agora é sempre 1, pegamos o primeiro (e único) item
    amostra_escolhida = highest_res_objects[0] 
    
    # 6. Preparar os dados e visualizar com PyVista
    # (O CÓDIGO ABAIXO É IDÊNTICO AO SEU SCRIPT ANTERIOR)
    # -------------------------------------------------------------------------
    voxel_grid = amostra_escolhida.squeeze().numpy()
    voxel_grid_bool = voxel_grid > 0.0 

    grid = pv.ImageData()
    # grid.dimensions = np.array(voxel_grid_bool.shape) + 1
    grid.dimensions = np.array(voxel_grid.shape) + 1

    grid.cell_data["values"] = voxel_grid_bool.flatten(order="F")
    
    plotter = pv.Plotter(window_size=[800, 800], line_smoothing=True)
    
    surface_mesh = grid.threshold(0.5)
    edges_mesh = grid.extract_all_edges() #

    def clip_with_box(box):
        clipped_solid = surface_mesh.clip_box(box, invert=False)
        clipped_edges = edges_mesh.clip_box(box, invert=False)
        
        plotter.add_mesh(clipped_solid, 
                         color='silver', 
                         show_edges=True,
                         edge_color='silver',
                         name='main_solid')
        
        plotter.add_mesh(clipped_edges, 
                         color='gray', 
                         line_width=0.5,
                         opacity=0.1,
                         name='main_edges')

    plotter.add_mesh(surface_mesh, 
                     color='silver', 
                     show_edges=True,
                     edge_color='silver',
                     name='main_solid')
                     
    plotter.add_mesh(edges_mesh, color='black', line_width=2, name='main_edges')
    
    plotter.add_box_widget(
        callback=clip_with_box,
        factor=1.2,
        color='gray'
    )
    
    plotter.show_grid()
    print("Janela do PyVista aberta.")
    print("Instruções: Arraste as faces da caixa cinza para 'fatiar' o objeto 3D.")
    
    plotter.show()