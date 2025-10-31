# check_data.py
#
# Script para visualizar as amostras de dados REAIS (do data_loader)
# antes de iniciar o treinamento da GAN.
#
import pyvista as pv
import numpy as np

# Importa as funções de geração de dados do seu data_loader
from data_loader import criar_cubo_3d, criar_canais_3d

# =============================================================================
# --- CONFIGURAÇÃO ---
# Escolha qual classe você quer visualizar:
# 0 = Fácies Maciça (Cubo)
# 1 = Fácies de Canal
CLASSE_PARA_VISUALIZAR = 1
# =============================================================================

if __name__ == '__main__':
    
    GRID_SIZE = 32 # Deve ser o mesmo do seu config.py (escala mais alta)

    # 1. Gerar os dados 3D
    if CLASSE_PARA_VISUALIZAR == 0:
        print(f"Gerando amostra da CLASSE 0: Fácies Maciça (Cubo)...")
        voxel_grid = criar_cubo_3d(grid_size=GRID_SIZE)
    else:
        print(f"Gerando amostra da CLASSE 1: Fácies de Canal...")
        voxel_grid = criar_canais_3d(grid_size=GRID_SIZE)

    print(f"Shape do grid gerado: {voxel_grid.shape}")

    # 2. Preparar os dados para o PyVista
    # (Este bloco de código é copiado do seu visualize.py)
    # -------------------------------------------------------------------------
     

    # Cria o objeto ImageData do PyVista
    grid = pv.ImageData()
    grid.dimensions = np.array(voxel_grid.shape) + 1

    # Binariza o grid. > 0.5 funciona para ambos os casos.
    voxel_grid_bool = voxel_grid > 0.5
    
    # 'order="F"' é importante para PyVista alinhar os dados corretamente
    grid.cell_data["values"] = voxel_grid_bool.flatten(order="F") 

    # Cria a malha de superfície (o objeto sólido)
    surface_mesh = grid.threshold(0.5)
    
    # Cria a malha das bordas (o "wireframe")
    edges_mesh = grid.extract_all_edges() 
    
    # 3. Configurar o Plotter
    # (Este bloco também é adaptado do seu visualize.py)
    # -------------------------------------------------------------------------
    plotter = pv.Plotter(window_size=[800, 800], line_smoothing=True)

    # --- Função de Callback para o Box Widget ---
    # Permite "fatiar" o objeto interativamente
    def clip_with_box(box):
        # Limpa plots anteriores para evitar sobreposição
        plotter.remove_actor('main_solid')
        plotter.remove_actor('main_edges')
        
        # Recorta a malha sólida e as bordas
        clipped_solid = surface_mesh.clip_box(box, invert=False)
        clipped_edges = edges_mesh.clip_box(box, invert=False)
        
        # Adiciona as malhas recortadas
        plotter.add_mesh(clipped_solid, 
                         color='pink', 
                         show_edges=True,
                         edge_color='pink',
                         name='main_solid')
        
        plotter.add_mesh(clipped_edges, 
                         color='gray', 
                         line_width=0.5,
                         opacity=0.2,
                         name='main_edges')
    # --- Fim do Callback ---

    # Adiciona a malha inicial (completa)
    plotter.add_mesh(surface_mesh, 
                     color='silver', 
                     show_edges=True,
                     edge_color='silver',
                     name='main_solid')
                     
    plotter.add_mesh(edges_mesh, color='gray', line_width=0.5, opacity=0.2, name='main_edges')
    
    # Adiciona o "Box Widget" interativo
    plotter.add_box_widget(
        callback=clip_with_box,
        factor=1.2,
        color='gray'
    )
    
    plotter.show_grid()
    print("Janela do PyVista aberta.")
    print("Instruções: Arraste as faces da caixa cinza para 'fatiar' o objeto 3D.")
    
    plotter.show()