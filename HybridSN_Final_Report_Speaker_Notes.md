# HybridSN 期末口頭報告講稿

## Slide 1｜封面，約 20 秒
大家好，我是〔姓名〕，今天要報告的論文是 *HybridSN: Exploring 3-D–2-D CNN Feature Hierarchy for Hyperspectral Image Classification*，發表在 IEEE Geoscience and Remote Sensing Letters。  
我選這篇論文的原因是，它針對高光譜影像分類，同時處理 spectral 與 spatial information，並用 3-D CNN 加 2-D CNN 的方式降低純 3-D CNN 的計算負擔。

## Slide 2｜論文介紹，約 60 秒
這篇論文要解決的問題是，高光譜影像每個 pixel 都有很多 spectral bands，所以它不是一般 RGB 影像。  
如果只用 2-D CNN，模型主要看到空間紋理，會比較難學到 band 之間的關係；如果只用深層 3-D CNN，雖然可以同時看 spectral 和 spatial，但計算量比較大。

HybridSN 的做法是先用三層 3-D CNN 擷取 spectral-spatial feature，再接一層 2-D CNN 學更抽象的 spatial representation，最後用 fully connected layers 做 16 類分類。  
論文的主要貢獻是：第一，結合 3-D 與 2-D CNN；第二，在 Indian Pines、Pavia University、Salinas 等高光譜資料集上和 SVM、2-D CNN、3-D CNN、M3D-CNN、SSRN 等方法比較。

## Slide 3｜我的實作設定，約 45 秒
我的實作使用 Indian Pines dataset，資料檔是 `Indian_pines_corrected.mat` 和 `Indian_pines_gt.mat`。  
輸入先取 25×25 的 spatial patch，spectral dimension 則透過 PCA 或 MNF 降到 30 components。

模型架構重現 HybridSN：三層 3-D convolution，接一層 2-D convolution，再接 fully connected layers。  
訓練設定是 Adam optimizer、learning rate 0.0005、batch size 128、100 epochs。  
這裡和論文不同的是，論文使用 batch size 256、learning rate 0.001，所以後面如果結果有差距，我會從這些設定差異來分析。

## Slide 4｜PCA/MNF 前處理，約 45 秒
這張圖顯示的是 PCA 和 MNF 的 component images。  
可以觀察到，PCA 的前幾個主成分保留了 Indian Pines 影像中主要地物的空間輪廓。

MNF 則進一步考慮 noise covariance，所以它不是只看 variance，而是比較接近 signal-to-noise 的排序。  
這代表模型輸入的 spectral cube 已經從原本高維 band 壓縮成較適合訓練的 30 維表示，能降低計算量，也減少冗餘 band 對分類的影響。

## Slide 5｜實驗結果，約 75 秒
這頁是結果表，PCA 版本的 OA、AA、Kappa 分別是 0.8281、0.8878、0.8079；MNF 版本分別是 0.9796、0.9741、0.9768。  
OA 是 overall accuracy，也就是所有測試樣本的整體正確率；AA 是 average accuracy，代表每個類別準確率的平均；Kappa 則衡量模型預測和 ground truth 的一致性。

這次 HybridSN + MNF 明顯高於 PCA，表示 MNF 的降噪與 signal-to-noise 排序對 Indian Pines 的分類很有幫助。  
不過 paper HybridSN 的 OA、AA、Kappa 是 0.9975、0.9971、0.9963，仍高於我的重現結果。

和論文結果的差距不需要迴避，因為我的 split、batch size、learning rate 都和論文不同，而且目前沒有加入資料增強。這些都會影響最終收斂程度。

## Slide 6｜可解釋性視覺化，約 40 秒
HybridSN 是 CNN 架構，不像 Vision Transformer 直接有 attention map。  
所以我目前先用 PCA/MNF loading weights 來解釋 spectral components 是由哪些原始 bands 組成。

這張圖顯示 PCA 和 MNF 在不同 spectral bands 上的權重分布。  
可以觀察到，不同 component 會強調不同波段，代表模型後續看到的不是原始 band，而是重新組合後的 spectral basis。

如果之後要補更完整的可解釋性，可以加入 Grad-CAM 或 feature activation map，比較正確與錯誤分類案例中模型關注的位置。

## Slide 7｜結論，約 30 秒
總結來說，我完成了 HybridSN 核心流程的重現：包含 Indian Pines 資料處理、PCA/MNF 前處理、3-D CNN 加 2-D CNN 的模型架構，以及訓練權重與視覺化輸出。

目前結果顯示 MNF 前處理能大幅改善重現表現，但和論文原始結果仍有差距。  
未來可以把設定改回論文的 batch size 256 和 learning rate 0.001，補上 confusion matrix、loss/accuracy curve，也可以加入 Pavia University 或 Salinas 做跨資料集測試。

以上是我的報告，謝謝大家。

## Q&A 準備
- Batch size：128。
- Learning rate：0.0005。
- Optimizer：Adam。
- 為什麼選 Indian Pines：資料集小、公開、論文有使用，適合重現 HybridSN。
- PCA 和 MNF 差別：PCA 最大化 variance；MNF 額外考慮 noise covariance。
- 為什麼不用 ViT attention map：HybridSN 是 CNN，不是 Transformer；可改用 Grad-CAM 或 activation map。
