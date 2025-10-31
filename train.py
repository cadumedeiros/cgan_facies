# train.py (Versão cGAN - Condicional)

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
import os
import time

# Importar as classes e configurações do nosso projeto cGAN
import config as cfg
from models import MSGAN_G, MSGAN_D
from data_loader import get_dataloader

# =============================================================================
# A LÓGICA PRINCIPAL DO SCRIPT
# =============================================================================
if __name__ == '__main__':
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Usando o dispositivo: {device}")

    # --- 1. PREPARAÇÃO ---
    os.makedirs(cfg.RESULTS_PATH, exist_ok=True)
    os.makedirs(cfg.MODELS_PATH, exist_ok=True)

    # Obter o DataLoader multi-escala (que agora retorna [imagens], rótulo)
    dataloader = get_dataloader(cfg.BATCH_SIZE, cfg.SCALES, cfg.NUM_WORKERS)

    # MUDANÇA: Criar as redes cGAN, passando o número de classes
    netG = MSGAN_G(cfg.NZ, cfg.NGF, cfg.NC, cfg.SCALES, cfg.N_CLASSES).to(device)
    netD = MSGAN_D(cfg.NC, cfg.NDF, cfg.SCALES, cfg.N_CLASSES).to(device)

    if torch.cuda.device_count() > 1:
        print(f"A usar {torch.cuda.device_count()} GPUs!")
        netG = nn.DataParallel(netG)
        netD = nn.DataParallel(netD)

    criterion = nn.MSELoss()
    optimizerD = optim.Adam(netD.parameters(), lr=cfg.LR_D, betas=(cfg.BETA1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=cfg.LR_G, betas=(cfg.BETA1, 0.999))

    # --- MUDANÇA: Criar e salvar ruído fixo E rótulos fixos ---
    fixed_noise = torch.randn(64, cfg.NZ, 1, 1, 1, device=device)
    # Vamos criar 32 rótulos '0' (Cubo) e 32 rótulos '1' (Esfera)
    fixed_labels = torch.cat([torch.zeros(32), torch.ones(32)], dim=0).long().to(device)
    
    torch.save(fixed_noise, 'fixed_noise.pt')
    torch.save(fixed_labels, 'fixed_labels.pt')
    print("Tensor de ruído fixo e rótulos fixos salvos.")

    real_label = 0.9 # One-Sided Label Smoothing
    fake_label = 0.0

    print("Iniciando o treinamento do modelo cGAN-MS-GAN 3D...")
    start_time = time.time()

    # --- 2. O LOOP DE TREINAMENTO ---
    for epoch in range(cfg.NUM_EPOCHS):
        for i, data in enumerate(dataloader, 0):
            
            # --- (1) Atualizar a EQUIPE de Discriminadores ---
            netD.zero_grad()
            
            # MUDANÇA: Desempacotar dados (lista de imagens) E rótulos
            real_data_list = data[0]
            labels = data[1].to(device) # Rótulos (ex: [0, 1, 1, 0, ...])
            
            real_cubes_all_scales = [d.to(device) for d in real_data_list]
            b_size = real_cubes_all_scales[0].size(0)
            
            # --- Treinar com o lote de cubos REAIS ---
            label = torch.full((b_size,), real_label, dtype=torch.float, device=device)
            
            # MUDANÇA: Passar as imagens REAIS e seus RÓTULOS para o netD
            predictions_real = netD(real_cubes_all_scales, labels) 
            
            errD_real_total = 0
            for pred_real in predictions_real:
                errD_real_total += criterion(pred_real.view(-1), label)
                
            errD_real_total.backward()

            # --- Treinar com o lote de cubos FALSOS ---
            noise = torch.randn(b_size, cfg.NZ, 1, 1, 1, device=device)
            
            # MUDANÇA: Gerar imagens FALSAS condicionadas aos RÓTULOS do lote
            # (Poderíamos usar rótulos aleatórios, mas usar os do lote é comum e eficaz)
            fake_cubes_all_scales = netG(noise, labels)
            
            label.fill_(fake_label)
            
            # MUDANÇA: Passar as imagens FALSAS e seus RÓTULOS para o netD
            predictions_fake = netD([f.detach() for f in fake_cubes_all_scales], labels)
            
            errD_fake_total = 0
            for pred_fake in predictions_fake:
                errD_fake_total += criterion(pred_fake.view(-1), label)

            errD_fake_total.backward()
            
            errD = errD_real_total + errD_fake_total
            optimizerD.step()

            # --- (2) Atualizar a EQUIPE de Geradores ---
            netG.zero_grad()
            label.fill_(real_label)
            
            # MUDANÇA: Passar as imagens FALSAS e seus RÓTULOS para o netD (sem detach)
            predictions_fake_for_G = netD(fake_cubes_all_scales, labels)
            
            errG_total = 0
            for pred_fake in predictions_fake_for_G:
                errG_total += criterion(pred_fake.view(-1), label)
                
            errG_total.backward()
            optimizerG.step()
            
            # Relatório de Progresso
            if i % 50 == 0:
                print(f'[{epoch+1}/{cfg.NUM_EPOCHS}][{i}/{len(dataloader)}] '
                      f'Loss_D: {errD.item():.4f} Loss_G: {errG_total.item():.4f}')

        # --- Visualização e Checkpoints (a cada 10 épocas) ---
        if (epoch + 1) % 5 == 0: 
            
            netG.eval()
            with torch.no_grad():
                # MUDANÇA: Gerar imagens usando o ruído fixo E os rótulos fixos
                fake_samples_list_gpu = netG(fixed_noise, fixed_labels)
            netG.train() 

            highest_res_samples = fake_samples_list_gpu[-1].detach().cpu()
            central_slice = highest_res_samples[:, :, cfg.SCALES[-1] // 2, :, :]
            vutils.save_image(central_slice, f"{cfg.RESULTS_PATH}/fake_samples_epoch_{epoch+1}.png", normalize=True)
            
            try:
                torch.save(netG.module.state_dict(), f'{cfg.MODELS_PATH}/generator_epoch_{epoch+1}.pth')
            except AttributeError:
                torch.save(netG.state_dict(), f'{cfg.MODELS_PATH}/generator_epoch_{epoch+1}.pth')
                
            print(f"*** Imagem e Checkpoint da época {epoch+1} salvos! ***")

    # --- FIM DO LOOP DE TREINAMENTO ---
    end_time = time.time()
    # ... (código de tempo idêntico) ...

    # --- Salvar o modelo final ---
    final_model_path = os.path.join(cfg.MODELS_PATH, 'generator_final.pth')
    try:
        torch.save(netG.module.state_dict(), final_model_path)
    except AttributeError:
        torch.save(netG.state_dict(), final_model_path)
    print(f"Modelo final do Gerador salvo em {final_model_path}")