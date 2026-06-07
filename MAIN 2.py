# -*- coding: utf-8 -*-
"""
Created on Sun May 24 19:06:03 2026

@author: USER
"""

#import urllib.request

#urllib.request.urlretrieve("http://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines_corrected.mat", "Indian_pines_corrected.mat")
#urllib.request.urlretrieve("http://www.ehu.eus/ccwintco/uploads/c/c4/Indian_pines_gt.mat", "Indian_pines_gt.mat")
#print("下载完成！")

import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
import os
#from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
# spectral is not required for this script.
import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class_num = 16

class HybridSN(nn.Module):
  def __init__(self, num_classes=16):
    super(HybridSN, self).__init__()
    # conv1：（1, 30, 25, 25）， 8个 7x3x3 的卷积核 ==>（8, 24, 23, 23）
    self.conv1 = nn.Conv3d(1, 8, (7, 3, 3))
    # conv2：（8, 24, 23, 23）， 16个 5x3x3 的卷积核 ==>（16, 20, 21, 21）
    self.conv2 = nn.Conv3d(8, 16, (5, 3, 3))
    # conv3：（16, 20, 21, 21），32个 3x3x3 的卷积核 ==>（32, 18, 19, 19）
    self.conv3 = nn.Conv3d(16, 32, (3, 3, 3))
    # conv3_2d （576, 19, 19），64个 3x3 的卷积核 ==>（（64, 17, 17）
    self.conv3_2d = nn.Conv2d(576, 64, (3,3))
    # 全连接层（256个节点）
    self.dense1 =  nn.Linear(18496,256)
    # 全连接层（128个节点）
    self.dense2 =  nn.Linear(256,128)
    # 最终输出层(16个节点)
    self.out = nn.Linear(128, num_classes)
    #  Dropout（0.4)
    self.drop = nn.Dropout(p=0.4)
    # 这是个坑， 下面细说
    # self.soft = nn.LogSoftmax(dim=1)
    # 激活函数ReLU
    self.relu = nn.ReLU()
  def forward(self, x):
    out = self.relu(self.conv1(x))
    out = self.relu(self.conv2(out))
    out = self.relu(self.conv3(out))
    # 进行二维卷积，因此把前面的 32*18 reshape 一下，得到 （576, 19, 19）
    out = out.view(-1, out.shape[1] * out.shape[2], out.shape[3], out.shape[4])
    out = self.relu(self.conv3_2d(out))
    # flatten 操作，变为 18496 维的向量，
    out = out.view(out.size(0), -1)
    out = self.dense1(out)
    out = self.drop(out)
    out = self.dense2(out)
    out = self.drop(out)
    out = self.out(out)
    #out = self.soft(out)
    return out


# 随机输入，测试网络结构是否通
x = torch.randn(1, 1, 30, 25, 25)
net = HybridSN()
y = net(x)
print(y.shape)
'''
torch.Size([1, 16])
'''
# 手刻 PCA，不使用 sklearn PCA
def applyPCA(X, numComponents):
    # X 原始形狀: H, W, Bands
    h, w, bands = X.shape

    # reshape 成 2D: pixels x bands
    X_2d = np.reshape(X, (-1, bands))

    # 轉成 float32，避免整數計算問題
    X_2d = X_2d.astype(np.float32)

    # 1. 資料中心化：每個 band 減掉平均值
    mean = np.mean(X_2d, axis=0)
    X_centered = X_2d - mean

    # 2. 計算 covariance matrix
    cov_matrix = np.cov(X_centered, rowvar=False)

    # 3. 特徵值分解
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    # 4. 由大到小排序特徵值
    sorted_index = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[sorted_index]
    eigenvectors = eigenvectors[:, sorted_index]
    explained_variance_ratio = eigenvalues / np.sum(eigenvalues)

    # 5. 取前 numComponents 個主成分
    selected_vectors = eigenvectors[:, :numComponents]

    # 6. 投影到 PCA 空間
    X_pca = np.dot(X_centered, selected_vectors)

    # 7. whitening，對應你原本 sklearn PCA 的 whiten=True
    X_pca = X_pca / np.sqrt(eigenvalues[:numComponents] + 1e-8)

    # reshape 回 H, W, numComponents
    X_pca = np.reshape(X_pca, (h, w, numComponents))

    return X_pca, selected_vectors, eigenvalues[:numComponents], explained_variance_ratio[:numComponents]

def visualizePCA(X_pca, pca_vectors, pca_eigenvalues, explained_variance_ratio, output_dir='pca_outputs'):
    os.makedirs(output_dir, exist_ok=True)

    pc_count = min(6, X_pca.shape[2])
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.ravel()
    for i in range(pc_count):
        pc_image = X_pca[:, :, i]
        im = axes[i].imshow(pc_image, cmap='gray')
        axes[i].set_title('PC{} image'.format(i + 1))
        axes[i].axis('off')
        fig.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
    for i in range(pc_count, len(axes)):
        axes[i].axis('off')
    fig.suptitle('PCA principal component images')
    fig.tight_layout()
    component_image_path = os.path.join(output_dir, 'pca_component_images.png')
    fig.savefig(component_image_path, dpi=300)
    plt.close(fig)

    x_axis = np.arange(1, len(explained_variance_ratio) + 1)
    cumulative_ratio = np.cumsum(explained_variance_ratio)
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.bar(x_axis, explained_variance_ratio, color='steelblue', label='Explained variance ratio')
    ax1.set_xlabel('Principal component')
    ax1.set_ylabel('Explained variance ratio')
    ax1.set_xticks(x_axis)
    ax1.grid(axis='y', linestyle='--', alpha=0.4)

    ax2 = ax1.twinx()
    ax2.plot(x_axis, cumulative_ratio, color='darkorange', marker='o', label='Cumulative ratio')
    ax2.set_ylabel('Cumulative explained variance ratio')
    ax2.set_ylim(0, min(1.05, max(1.0, cumulative_ratio[-1] + 0.05)))

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')
    fig.suptitle('PCA explained variance')
    fig.tight_layout()
    variance_path = os.path.join(output_dir, 'pca_explained_variance.png')
    fig.savefig(variance_path, dpi=300)
    plt.close(fig)

    loading_count = min(3, pca_vectors.shape[1])
    band_axis = np.arange(1, pca_vectors.shape[0] + 1)
    fig, ax = plt.subplots(figsize=(11, 6))
    for i in range(loading_count):
        ax.plot(band_axis, pca_vectors[:, i], label='PC{}'.format(i + 1))
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Original spectral band')
    ax.set_ylabel('Loading weight')
    ax.set_title('PCA loading weights')
    ax.grid(linestyle='--', alpha=0.4)
    ax.legend()
    fig.tight_layout()
    loading_path = os.path.join(output_dir, 'pca_loadings.png')
    fig.savefig(loading_path, dpi=300)
    plt.close(fig)

    np.savetxt(os.path.join(output_dir, 'pca_eigenvalues.csv'), pca_eigenvalues, delimiter=',')
    np.savetxt(os.path.join(output_dir, 'pca_explained_variance_ratio.csv'), explained_variance_ratio, delimiter=',')
    np.savetxt(os.path.join(output_dir, 'pca_loading_vectors.csv'), pca_vectors, delimiter=',')

    print('\nPCA visualization files saved:')
    print('  {}'.format(component_image_path))
    print('  {}'.format(variance_path))
    print('  {}'.format(loading_path))
    print('\nPCA explained variance ratio:')
    for i, ratio in enumerate(explained_variance_ratio):
        cumulative = np.sum(explained_variance_ratio[:i + 1])
        print('PC{}: {:.6f}, cumulative: {:.6f}'.format(i + 1, ratio, cumulative))
'''
# 对高光谱数据 X 应用 PCA 变换
def applyPCA(X, numComponents):
    newX = np.reshape(X, (-1, X.shape[2]))
    pca = PCA(n_components=numComponents, whiten=True)
    newX = pca.fit_transform(newX)
    newX = np.reshape(newX, (X.shape[0], X.shape[1], numComponents))
    return newX
'''
# 对单个像素周围提取 patch 时，边缘像素就无法取了，因此，给这部分像素进行 padding 操作
def padWithZeros(X, margin=2):
    newX = np.zeros((X.shape[0] + 2 * margin, X.shape[1] + 2* margin, X.shape[2]))
    x_offset = margin
    y_offset = margin
    newX[x_offset:X.shape[0] + x_offset, y_offset:X.shape[1] + y_offset, :] = X
    return newX

# 在每个像素周围提取 patch ，然后创建成符合 keras 处理的格式
def createImageCubes(X, y, windowSize=5, removeZeroLabels = True):
    # 给 X 做 padding
    margin = int((windowSize - 1) / 2)
    zeroPaddedX = padWithZeros(X, margin=margin)
    # split patches
    patchesData = np.zeros((X.shape[0] * X.shape[1], windowSize, windowSize, X.shape[2]))
    patchesLabels = np.zeros((X.shape[0] * X.shape[1]))
    patchIndex = 0
    for r in range(margin, zeroPaddedX.shape[0] - margin):
        for c in range(margin, zeroPaddedX.shape[1] - margin):
            patch = zeroPaddedX[r - margin:r + margin + 1, c - margin:c + margin + 1]   
            patchesData[patchIndex, :, :, :] = patch
            patchesLabels[patchIndex] = y[r-margin, c-margin]
            patchIndex = patchIndex + 1
    if removeZeroLabels:
        patchesData = patchesData[patchesLabels>0,:,:,:]
        patchesLabels = patchesLabels[patchesLabels>0]
        patchesLabels -= 1
    return patchesData, patchesLabels

def splitTrainTestSet(X, y, testRatio, randomState=345):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=testRatio, random_state=randomState, stratify=y)
    return X_train, X_test, y_train, y_test

# 地物类别
class_num = 16
X = sio.loadmat('Indian_pines_corrected.mat')['indian_pines_corrected']
y = sio.loadmat('Indian_pines_gt.mat')['indian_pines_gt']

# 用于测试样本的比例
test_ratio = 0.90
# 每个像素周围提取 patch 的尺寸
patch_size = 25
# 使用 PCA 降维，得到主成分的数量
pca_components = 30

print('Hyperspectral data shape: ', X.shape)
print('Label shape: ', y.shape)

print('\n... ... PCA tranformation ... ...')
X_pca, pca_vectors, pca_eigenvalues, explained_variance_ratio = applyPCA(X, numComponents=pca_components)
print('Data shape after PCA: ', X_pca.shape)
print('PCA loading vectors shape: ', pca_vectors.shape)
visualizePCA(X_pca, pca_vectors, pca_eigenvalues, explained_variance_ratio)

print('\n... ... create data cubes ... ...')
X_pca, y = createImageCubes(X_pca, y, windowSize=patch_size)
print('Data cube X shape: ', X_pca.shape)
print('Data cube y shape: ', y.shape)

print('\n... ... create train & test data ... ...')
Xtrain, Xtest, ytrain, ytest = splitTrainTestSet(X_pca, y, test_ratio)
print('Xtrain shape: ', Xtrain.shape)
print('Xtest  shape: ', Xtest.shape)

# 改变 Xtrain, Ytrain 的形状，以符合 keras 的要求
Xtrain = Xtrain.reshape(-1, patch_size, patch_size, pca_components, 1)
Xtest  = Xtest.reshape(-1, patch_size, patch_size, pca_components, 1)
print('before transpose: Xtrain shape: ', Xtrain.shape) 
print('before transpose: Xtest  shape: ', Xtest.shape) 

# 为了适应 pytorch 结构，数据要做 transpose
Xtrain = Xtrain.transpose(0, 4, 3, 1, 2)
Xtest  = Xtest.transpose(0, 4, 3, 1, 2)
print('after transpose: Xtrain shape: ', Xtrain.shape) 
print('after transpose: Xtest  shape: ', Xtest.shape) 


""" Training dataset"""
class TrainDS(torch.utils.data.Dataset): 
    def __init__(self):
        self.len = Xtrain.shape[0]
        self.x_data = torch.FloatTensor(Xtrain)
        self.y_data = torch.LongTensor(ytrain)        
    def __getitem__(self, index):
        # 根据索引返回数据和对应的标签
        return self.x_data[index], self.y_data[index]
    def __len__(self): 
        # 返回文件数据的数目
        return self.len

""" Testing dataset"""
class TestDS(torch.utils.data.Dataset): 
    def __init__(self):
        self.len = Xtest.shape[0]
        self.x_data = torch.FloatTensor(Xtest)
        self.y_data = torch.LongTensor(ytest)
    def __getitem__(self, index):
        # 根据索引返回数据和对应的标签
        return self.x_data[index], self.y_data[index]
    def __len__(self): 
        # 返回文件数据的数目
        return self.len

# 创建 trainloader 和 testloader
trainset = TrainDS()
testset  = TestDS()
train_loader = torch.utils.data.DataLoader(dataset=trainset, batch_size=128, shuffle=True, num_workers=0)
test_loader  = torch.utils.data.DataLoader(dataset=testset,  batch_size=128, shuffle=False, num_workers=0)

# 使用GPU训练，可以在菜单 "代码执行工具" -> "更改运行时类型" 里进行设置
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 网络放到GPU上
net = HybridSN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters(), lr=0.0005)
MODEL_PATH = "HybridSN_IndianPines.pth"

import os

# 開始訓練 / 載入模型
if os.path.exists(MODEL_PATH):
    print("偵測到已訓練模型，直接載入：", MODEL_PATH)
    net.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    net.to(device)
    print("模型載入完成，不需要重新訓練")

else:
    print("沒有找到模型，開始訓練...")

    total_loss = 0
    for epoch in range(100):
        net.train()

        for i, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.to(device)
            labels = labels.to(device)

            # 優化器梯度歸零
            optimizer.zero_grad()

            # 正向傳播 + 反向傳播 + 更新
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print('[Epoch: %d]   [loss avg: %.4f]   [current loss: %.4f]' %
              (epoch + 1, total_loss / (epoch + 1), loss.item()))

    print('Finished Training')

    # 儲存模型
    torch.save(net.state_dict(), MODEL_PATH)
    print("模型已儲存：", MODEL_PATH)

count = 0
net.eval()

# 模型測試
with torch.no_grad():
    for inputs, _ in test_loader:
        inputs = inputs.to(device)
        outputs = net(inputs)

        outputs = np.argmax(outputs.detach().cpu().numpy(), axis=1)

        if count == 0:
            y_pred_test = outputs
            count = 1
        else:
            y_pred_test = np.concatenate((y_pred_test, outputs))

# 生成分類報告
classification = classification_report(ytest, y_pred_test, digits=4)
print(classification)

# =========================
# OA / AA / Kappa
# =========================

# OA：Overall Accuracy
oa = accuracy_score(ytest, y_pred_test)

# Confusion Matrix
cm = confusion_matrix(ytest, y_pred_test)

# 每一類的 Accuracy
each_acc = np.diag(cm) / np.sum(cm, axis=1)

# 避免某類沒有樣本造成 nan
each_acc = np.nan_to_num(each_acc)

# AA：Average Accuracy
aa = np.mean(each_acc)

# Kappa
kappa = cohen_kappa_score(ytest, y_pred_test)

print("OA: {:.4f}".format(oa))
print("AA: {:.4f}".format(aa))
print("Kappa: {:.4f}".format(kappa))

print("Each class accuracy:")
for i, acc in enumerate(each_acc):
    print("Class {}: {:.4f}".format(i + 1, acc))

