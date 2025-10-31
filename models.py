# models.py (Versão cGAN - Condicional)

import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Funções Auxiliares de Condicionamento ---

def _prepare_labels(labels, n_classes, target_shape):
    """
    Converte rótulos (ex: [0, 1]) em um volume 3D para concatenação.
    target_shape é (N, C, D, H, W) da imagem.
    """
    N = target_shape[0]
    D, H, W = target_shape[2:]
    
    # Converte para one-hot: [N] -> [N, n_classes]
    labels_one_hot = nn.functional.one_hot(labels, n_classes)
    
    # Expande para 3D: [N, n_classes] -> [N, n_classes, 1, 1, 1]
    labels_one_hot = labels_one_hot.view(N, n_classes, 1, 1, 1)
    
    # Expande para o tamanho espacial completo: [N, n_classes, D, H, W]
    labels_volume = labels_one_hot.expand(N, n_classes, D, H, W)
    
    return labels_volume

# =============================================================================
# BLOCOS DE CONSTRUÇÃO (AGORA CONDICIONAIS)
# =============================================================================

class Generator_8(nn.Module):
    """Gerador 8x8x8 (MAIS PROFUNDO). RECEBE (NZ + N_CLASSES)"""
    def __init__(self, in_channels, ngf, nc): # in_channels = NZ + N_CLASSES
        super(Generator_8, self).__init__()
        self.main = nn.Sequential(
            # Entrada (in_channels) x 1x1x1
            
            # 1. Bloco 1: 1x1x1 -> 2x2x2
            nn.ConvTranspose3d(in_channels, ngf * 4, 2, 1, 0, bias=False), 
            nn.InstanceNorm3d(ngf * 4),
            nn.ReLU(True),
            
            # 2. Bloco 2: 2x2x2 -> 4x4x4
            nn.ConvTranspose3d(ngf * 4, ngf * 2, 4, 2, 1, bias=False), 
            nn.InstanceNorm3d(ngf * 2),
            nn.ReLU(True),

            # 3. Bloco 3: 4x4x4 -> 8x8x8
            nn.ConvTranspose3d(ngf * 2, nc, 4, 2, 1, bias=False), 
            nn.Tanh()
        )
    def forward(self, input):
        return self.main(input)

class Generator_32(nn.Module):
    """
    Gerador de REFINAMENTO 32x32x32 (Versão Residual).
    Ele aprende a 'adicionar detalhes' à imagem de entrada.
    """
    def __init__(self, in_channels, ngf, nc): # in_channels = NC + N_CLASSES
        super(Generator_32, self).__init__()
        
        # Este bloco agora aprende o "RESÍDUO" (os detalhes)
        self.residual_block = nn.Sequential(
            # (padding=1, kernel=3) mantém o tamanho 32x32x32
            nn.Conv3d(in_channels, ngf, 3, 1, 1, bias=False), #
            nn.InstanceNorm3d(ngf), #
            nn.ReLU(True),
            nn.Conv3d(ngf, ngf, 3, 1, 1, bias=False), #
            nn.InstanceNorm3d(ngf), #
            nn.ReLU(True),
            # Camada de Saída
            # Converte de volta para 'nc' canais
            nn.Conv3d(ngf, nc, 3, 1, 1, bias=False), #
            # IMPORTANTE: REMOVIDO o Tanh daqui
        )
        # O Tanh final é aplicado DEPOIS da soma residual
        self.tanh = nn.Tanh()

    def forward(self, input_image, input_label_volume):
        # input_image = [N, NC, 32, 32, 32] (vindo do upsample)
        # input_label_volume = [N, N_CLASSES, 32, 32, 32]
        
        # 1. Concatena a imagem e o rótulo para o bloco de convolução
        conv_input = torch.cat([input_image, input_label_volume], dim=1)
        
        # 2. Calcula os "detalhes" (o resíduo)
        residual_details = self.residual_block(conv_input)
        
        # 3. A MÁGICA: Adiciona os detalhes à imagem de entrada original
        # Isso FORÇA o G_32 a usar a imagem de entrada (o núcleo)
        output = input_image + residual_details
        
        # 4. Aplica a ativação final
        return self.tanh(output)

class Discriminator_8(nn.Module):
    """Discriminador 8x8x8. AGORA RECEBE (NC + N_CLASSES)"""
    def __init__(self, in_channels, ndf):
        super(Discriminator_8, self).__init__()
        # 'in_channels' agora será NC + N_CLASSES
        self.main = nn.Sequential(
            nn.Conv3d(in_channels, ndf, 4, 2, 1, bias=False), #
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(ndf, 1, 4, 1, 0, bias=False), #
            # Removido Sigmoid para MSELoss
        )
    def forward(self, input):
        return self.main(input)

class Discriminator_32(nn.Module):
    """Discriminador 32x32x32. AGORA RECEBE (NC*2 + N_CLASSES)"""
    def __init__(self, in_channels, ndf): # in_channels virá como (NC*2 + N_CLASSES)
        super(Discriminator_32, self).__init__()
        # 'in_channels' agora será (NC*2 + N_CLASSES)
        self.main = nn.Sequential(
            nn.Conv3d(in_channels, ndf, 4, 2, 1, bias=False), #
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(ndf, ndf * 2, 4, 2, 1, bias=False), #
            nn.BatchNorm3d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(ndf * 2, ndf * 4, 4, 2, 1, bias=False), #
            nn.BatchNorm3d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(ndf * 4, 1, 4, 1, 0, bias=False), #
            # Removido Sigmoid para MSELoss
        )
    def forward(self, input):
        return self.main(input)

# =============================================================================
# CLASSES PRINCIPAIS DA MS-GAN (AGORA CONDICIONAIS)
# =============================================================================

class MSGAN_G(nn.Module):
    def __init__(self, nz, ngf, nc, scales, n_classes):
        super(MSGAN_G, self).__init__()
        self.scales = scales
        self.n_classes = n_classes
        
        self.generators = nn.ModuleList()
        # Gerador 8: Entrada = Ruído (NZ) + Rótulo (N_CLASSES)
        self.generators.append(Generator_8(nz + n_classes, ngf, nc))
        # Gerador 32: Entrada = Imagem (NC) + Rótulo (N_CLASSES)
        self.generators.append(Generator_32(nc + n_classes, ngf, nc))
            
        self.upsample = nn.Upsample(scale_factor=4, mode='trilinear', align_corners=False)

    def forward(self, noise, labels):
        # noise.shape = [N, NZ, 1, 1, 1]
        # labels.shape = [N]
        
        # Converte rótulos [N] -> [N, N_CLASSES, 1, 1, 1]
        labels_one_hot = nn.functional.one_hot(labels, self.n_classes).view(noise.shape[0], self.n_classes, 1, 1, 1)
        
        # Concatena Ruído e Rótulo
        g_input = torch.cat([noise, labels_one_hot], dim=1) # dim=1 é o canal
        
        # 1. Gerador 8 (a partir do ruído + rótulo)
        previous_output = self.generators[0](g_input)
        all_outputs = [previous_output]
        
        # Upsample de 8x8x8 para 32x32x32
        upsampled_output = self.upsample(previous_output)

        # 2. Gerador 32 (a partir da img_8_upsampled + rótulo)
        # Prepara o rótulo para a escala 32x32x32
        label_volume_32 = labels_one_hot.expand(noise.shape[0], self.n_classes, 32, 32, 32)
        
        # Concatena Imagem e Rótulo
        current_output = self.generators[1](upsampled_output, label_volume_32)
        all_outputs.append(current_output)
            
        return all_outputs

class MSGAN_D(nn.Module):
    def __init__(self, nc, ndf, scales, n_classes):
        super(MSGAN_D, self).__init__()
        self.scales = scales
        self.n_classes = n_classes
        
        self.discriminators = nn.ModuleList()
        # D_8 recebe Imagem (NC) + Rótulo (N_CLASSES)
        self.discriminators.append(Discriminator_8(nc + n_classes, ndf))
        # D_32 recebe Imagem_32 (NC) + Imagem_8_upscaled (NC) + Rótulo (N_CLASSES)
        self.discriminators.append(Discriminator_32((nc * 2) + n_classes, ndf))

    def forward(self, images, labels):
        # images = [tensor_8, tensor_32]
        # labels.shape = [N]
        
        predictions = []
        for i in range(len(self.scales)):

            if i == 0:
                # Lógica original para D_8
                image_scale_8 = images[0]
                label_volume_8 = _prepare_labels(labels, self.n_classes, image_scale_8.shape)
                d_input = torch.cat([image_scale_8, label_volume_8], dim=1)
                prediction = self.discriminators[0](d_input)

            elif i == 1:
                # --- NOVA LÓGICA PARA D_32 ---
                image_scale_32 = images[1] # [N, NC, 32, 32, 32]
                image_scale_8 = images[0]   # [N, NC, 8, 8, 8]

                # Fazer o upsample da imagem 8x8x8 para 32x32x32
                # (Precisamos importar 'torch.nn.functional as F' no topo do models.py)
                image_scale_8_upsampled = F.interpolate(image_scale_8, scale_factor=4, mode='trilinear', align_corners=False)

                # Preparar o rótulo
                label_volume_32 = _prepare_labels(labels, self.n_classes, image_scale_32.shape)

                # Concatenar TUDO
                d_input = torch.cat([
                    image_scale_32,          # [N, NC, 32, 32, 32]
                    image_scale_8_upsampled, # [N, NC, 32, 32, 32]
                    label_volume_32          # [N, N_CLASSES, 32, 32, 32]
                ], dim=1)

                prediction = self.discriminators[1](d_input)
            
            predictions.append(prediction)
            
        return predictions