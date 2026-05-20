exec(open("./PyScript/SagMSI-main/config.py").read())
exec(open("./PyScript/SagMSI-main/used_libs.py").read())
print('config & used_libs loading success')
from utilis import generate_label_colours
from config import get_arguments, device
import torch

parser = get_arguments()
args,_ = parser.parse_known_args()

loss_AE_MSE = nn.MSELoss()
#loss_bce = nn.BCELoss()

def train_AE_model(model, data, epochs, optimizer,early_stopping=False,patience=15,save_path="./",args=args):

    loss_values = []
    latent_vecs = []
    # 在训练循环前添加早停相关变量
    best_loss = float('inf')
    no_improve_epoch = 0
    for epoch in range(epochs):

        latent_vecs, outputs = model(data)

        #Compute the reconstruction loss (MSE)
        loss = loss_AE_MSE(outputs, data)
        #loss = loss_bce(outputs, data)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_values.append(loss.item())

        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}')
        # 计算epoch的平均loss
        epoch_loss = loss.item()

        # 早停逻辑
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            no_improve_epoch = 0
            # 可以在这里保存最佳模型
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
            }, f'{save_path}/AE_best_model.pth')
            print(f"Saved best model at epoch {epoch} with loss {best_loss:.4f}")
        else:
            no_improve_epoch += 1
            if no_improve_epoch >= patience and early_stopping:
                print(f'Early stopping at epoch {epoch} as loss did not improve for {patience} epochs')
                break
    if early_stopping:
        checkpoint = torch.load(f'{save_path}/AE_best_model.pth')
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded best model from epoch {checkpoint['epoch']} with loss {checkpoint['loss']:.4f}")
        latent_vecs, outputs = model(data)

    #encoder = latent_vecs.detach().numpy()
    #np.save(args.save_latent_space, encoder)
    np.save(args.save_AE_loss, loss_values)

    return latent_vecs

def train_GCN_model(model, num_epochs, optimizer, x, edge_index, edge_weight, custom_loss, num_nodes, edge_num,output_file,output_sagmap,early_stopping=False,patience=15,save_path="./",args=args):
    loss_values = []
    im_target_rgb = []
    #Training loop
    model.to(device)
    #
    x=x.to(device)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)
    #
    # 在训练循环前添加早停相关变量
    best_loss = float('inf')
    no_improve_epoch = 0
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        optimizer.zero_grad()
        output_target = model(x.to(device), edge_index.to(device), edge_weight.to(device))
        prediction = torch.argmax(output_target, dim=1)
        nLabels = len(torch.unique(prediction))  # 这个值会在num_classes范围内波动
        print(f'nLabels: {nLabels}')
        #normalized cut loss
        loss_cut = custom_loss(x, edge_index, edge_weight, output_target, device, num_nodes=num_nodes)

        loss_fn = torch.nn.CrossEntropyLoss()

        #Combine the normalized cut and CE loss
        loss_ce = loss_fn(output_target, prediction)
        t_loss = loss_cut + loss_ce

        t_loss.backward()
        optimizer.step()

        loss_value = t_loss.item()
        loss_values.append(t_loss.item())
        total_loss += t_loss.item()
        label_colours = generate_label_colours()
        im_target_rgb1 = np.array([label_colours[c % 100] for c in prediction])
        im_target_rgb = im_target_rgb1.reshape(args.height, args.width, 3).astype(np.uint8)
        im_target_rgb = cv2.cvtColor(im_target_rgb, cv2.COLOR_RGB2BGR)

        #cv2.imshow("output", im_target_rgb)
        #cv2.waitKey(50)
        #cv2.imwrite(f"results/{data_name}/{data_name}_sec_graph_seg_{edge_num}.png", im_target_rgb)
        cv2.imwrite(output_sagmap, im_target_rgb)

        #np.save(f"results/{data_name}/{data_name}_sec_graph_org_seg_{edge_num}.npy", prediction)
        #print(type(prediction))
        np.save(output_file, prediction.cpu().data.numpy())

        print('Epoch [{}/{}], Loss_loss_total: {:.4f}'.format(epoch + 1, num_epochs, total_loss))
        # 计算epoch的平均loss
        epoch_loss = t_loss.item()

        # 早停逻辑
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            no_improve_epoch = 0
            # 可以在这里保存最佳模型
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
            }, f'{save_path}/GCN_best_model.pth')
            print(f"Saved best model at epoch {epoch} with loss {best_loss:.4f}")
        else:
            no_improve_epoch += 1
            if no_improve_epoch >= patience and early_stopping:
                print(f'Early stopping at epoch {epoch} as loss did not improve for {patience} epochs')
                break
    if early_stopping:
        checkpoint = torch.load(f'{save_path}/GCN_best_model.pth')
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded best model from epoch {checkpoint['epoch']} with loss {checkpoint['loss']:.4f}")
        output_target = model(x.to(device), edge_index.to(device), edge_weight.to(device))
        prediction = torch.argmax(output_target, dim=1)
        label_colours = generate_label_colours()
        im_target_rgb1 = np.array([label_colours[c % 100] for c in prediction])
        im_target_rgb = im_target_rgb1.reshape(args.height, args.width, 3).astype(np.uint8)
        im_target_rgb = cv2.cvtColor(im_target_rgb, cv2.COLOR_RGB2BGR)

    #Saving the model
    #torch.save(model.state_dict(), f"results/{data_name}_model_.pth")
    #np.save(save_gcn_loss, loss_values)
    return  im_target_rgb
