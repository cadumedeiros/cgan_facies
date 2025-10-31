# config.py (Versão para a MS-GAN)

# =============================================================================
# PARÂMETROS GERAIS
# =============================================================================

# O número de escalas e suas respectivas resoluções.
# A primeira escala é a mais grossa (menor resolução).
SCALES = [8, 32]

BATCH_SIZE = 64
NUM_WORKERS = 8

# =============================================================================
# PARÂMETROS DA ARQUITETURA DOS MODELOS
# =============================================================================

# O número de classes que queremos condicionar (0=Cubo, 1=Esfera)
N_CLASSES = 2
# O número de canais nos dados 3D (1 para objetos binários).
NC = 1      
# Tamanho do vetor de ruído (latent vector) que inicia a cadeia.
NZ = 128    
# Profundidade das feature maps do Gerador. Usaremos um valor robusto.
NGF = 64   
# Profundidade das feature maps do Discriminador.
NDF = 64  

# =============================================================================
# PARÂMETROS DO TREINAMENTO
# =============================================================================

NUM_EPOCHS = 200 

LR_G = 0.0002     # Taxa de aprendizado do Gerador
LR_D = 0.0002     # Taxa de aprendizado do Discriminador      

BETA1 = 0.5       

# =============================================================================
# CAMINHOS E DIRETÓRIOS
# =============================================================================

RESULTS_PATH = 'results'
MODELS_PATH = 'saved_models'