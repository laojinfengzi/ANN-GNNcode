# !/usr/bin/python
# coding: utf8
# @Time    : 2020-03-25 19:09

import os
import argparse #用于解析命令行参?
import torch
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D #用于创建3D图形
import torch.nn.functional as F #提供神经网络激活函?
# import netTest
from torch import nn

# 训练次数
TRAIN_TIMES = 100
PATIENCE = 100#耐心参数，在多少个更新次数内损失函数没有减小则触发学习率的调
PRIDICTION_TOLERANCE = 0.01 #1%TOLERANCE of the real data  神经网络训练值与真实值的允许偏差

# 输入输出的数据维度，q'q'q这里都是1?
INPUT_FEATURE_DIM = 2 #Z,PV
OUTPUT_FEATURE_DIM = 1 #组分信息
# 隐含层中神经元的个数
# HIDDEN_1_DIM = 32
# HIDDEN_2_DIM = 8
# HIDDEN_3_DIM = 8
# HIDDEN_4_DIM = 4
# HIDDEN_5_DIM = 1




# ============================ step 1/6 导入数据 ============================
# 解析命令行参数
parser = argparse.ArgumentParser(description='Train PyTorch models for all components in a folder.')
parser.add_argument('--parentFolder', type=str, default='C:/Users/jsy/Desktop/PRP/daima/ANNdata/01.orgData/FGM_sprayH_850K_21O2', help='Path to the parent folder containing component data.')
parser.add_argument('--outputFolder', type=str, default='C:/Users/jsy/Desktop/PRP/daima/ANNdata/02.annGraph', help='Path to the output folder for saving models and results.')
parser.add_argument('--learningRate', type=float, default=0.001, help='Learning rate for training.')
args = parser.parse_args()
LEARNING_RATE = args.learningRate
# 创建输出目录
if not os.path.exists(args.outputFolder):
    os.makedirs(args.outputFolder)
    print("Directory ", args.outputFolder, " Created")
else:
    print("Directory ", args.outputFolder, " already exists")

# 遍历父文件夹中的所有文件
for filename in os.listdir(args.parentFolder):
    if filename.endswith('.txt'):  # 仅处理 .txt 文件
        fieldName = filename[:-4]  # 去掉文件扩展名
        dataFile = os.path.join(args.parentFolder, filename)
        animationPATH = os.path.join(args.outputFolder, 'animations', fieldName)
        graphsPATH = os.path.join(args.outputFolder, 'graphs', fieldName)

        # 创建子目录
        if not os.path.exists(animationPATH):
            os.makedirs(animationPATH)
            print("Directory ", animationPATH, " Created")
        else:
            print("Directory ", animationPATH, " already exists")
        if not os.path.exists(graphsPATH):
            os.makedirs(graphsPATH)
            print("Directory ", graphsPATH, " Created")
        else:
            print("Directory ", graphsPATH, " already exists")


    # 数据构?
    # 这里x_data、y_data都是tensor格式，在PyTorch0.4版本以后，也能进行反向传?
    # 所以不需要再转成Variable格式?
    # linspace函数用于生成一系列数据
    # unsqueeze函数可以将一维数据变成二维数据，在torch中只能处理二维数?
    # The number of Z and PV for creating the input array
    nZ=1001
    nPV=501
    Ztarget = np.linspace(0,1,nZ)
    Ctarget = np.square(np.linspace(0,1,nPV))
    FGM = pd.read_csv(dataFile, header=None)

    x=Ztarget
    y=Ctarget

    inputs_np = np.zeros((len(x)*len(y),2 )) #nZ个混合分数，同一个进度变量列矩阵
    outputs_np = np.zeros((len(x)*len(y),1 )) #固定Z和C处的组分物理?
    index = -1
    for C in range(len(y)):
        for Z in range(len(x)):    
            index += 1 #index?0开?
            inputs_np[index] = np.array([x[Z],y[C]])
            outputs_np[index] = np.array([FGM.at[C,Z]])


    xx_2D, yy_2D = np.meshgrid(x, y) #xx有nZ行，yy有nPV列，都是元素等差排列的向量，meshgrid生成网格坐标矩阵
    zz_2D = np.reshape(outputs_np,(len(y),len(x))) #每行的各个元素表示不同的混合分数
    '''
    x = [1, 2, 3]，y = [4, 5]，使? np.meshgrid() 函数后，会生成如下的 X ? Y 矩阵?
    x按行重复，y按列重复
    X = [[1, 2, 3],
        [1, 2, 3]]

    Y = [[4, 4, 4],
        [5, 5, 5]]
    '''

    x_data = torch.from_numpy(inputs_np).float() #将NumPy 数组 inputs_np 转换? PyTorch ? Tensor 对象，并且将数据类型设置? float，以便后续在 PyTorch 中进行深度学习模型的训练或推理操?
    y_data = torch.from_numpy(outputs_np).float() #tensor可看作Pytorch中的多维数组，用于存储和处理数据


    # randn函数用于生成服从正态分布的随机?
    y_data_real = y_data
    Min = y_data_real.min()
    Max = y_data_real.max()
    y_data = (y_data_real-Min)/(Max-Min)

    # ============================ step 2/6 选择模型 ============================

    # 建立网络
    class Batch_Net_5_2(nn.Module):
        """
        在上面的Activation_Net的基础上，增加了一个加快收敛速度的方法——批标准?
        """
        def __init__(self, in_dim, n_hidden_1, n_hidden_2, n_hidden_3, n_hidden_4, n_hidden_5, out_dim):
            super(Batch_Net_5_2, self).__init__()
            self.layer1 = nn.Sequential(nn.Linear(in_dim, n_hidden_1), nn.ReLU(True))
            self.layer2 = nn.Sequential(nn.Linear(n_hidden_1, n_hidden_2), nn.ReLU(True))
            self.layer3 = nn.Sequential(nn.Linear(n_hidden_2, n_hidden_3), nn.ReLU(True))
            self.layer4 = nn.Sequential(nn.Linear(n_hidden_3, n_hidden_4), nn.ReLU(True))
            self.layer5 = nn.Sequential(nn.Linear(n_hidden_4, n_hidden_5), nn.ReLU(True))
            self.layer6 = nn.Sequential(nn.Linear(n_hidden_5, out_dim))
    
        def forward(self, x):
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.layer5(x)
            x = self.layer6(x)
            return x

    net = Batch_Net_5_2(INPUT_FEATURE_DIM, 8, 16, 32, 16, 8, OUTPUT_FEATURE_DIM) #输入维度?2，输出维度为1
    # init_params(net)
    print(net)



    # ============================ step 3/6 选择优化?   =========================

    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE) #Adam动态调整学习率，自适应学习率优化算?


    # ============================ step 4/6 选择损失函数 =========================
    # 定义一个误差计算方?
    # Mean Square Error (MSE), MSELoss(), L2 loss
    # Mean Absolute Error (MAE), MAELoss(), L1 Loss
    loss_func = torch.nn.MSELoss()
    INITIAL_LOSS = loss_func(0*y_data, y_data) #初始损失，y_data是归一化的output
    LOSS_TOLERANCE = loss_func(0*y_data, PRIDICTION_TOLERANCE*y_data).data.numpy() #预测容忍度为0.01，data.numpy从tensor转换为numpy数组
    print('LOSS_TOLERANCE',LOSS_TOLERANCE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.2, threshold=PATIENCE/TRAIN_TIMES*LOSS_TOLERANCE, patience=PATIENCE)
    #创建动态调整学习率的调度器，factor：学习率的衰减因子；threshold：判断是否需要调整学习率；patience：耐心参数，在多少个更新次数内损失函数没有减小则触发学习率的调?
    fig = plt.figure()
    # ax = fig.gca(projection='3d') #创建3D坐标?
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_wireframe(xx_2D, yy_2D, zz_2D, color = 'blue',linewidth=1, rstride=10, cstride=10)
    # The second traning
    final_iteration = 0
    final_relative_error = 0.0
    # ============================ step 5/6 模型训练 ============================
    for i in range(TRAIN_TIMES):
        # 输入数据进行预测
        prediction = net(x_data)
        prediction_real = prediction*(Max-Min)+Min
        # 计算预测值与真值误差，注意参数顺序问题
        # 第一个参数为预测值，第二个为真?
        loss = loss_func(prediction, y_data)#*100/firstLoss
        # Change the learning rate
        #scheduler.step()
        scheduler.step(loss) #更新学习率，根据损失函数大小
        # 开始优化步?
        # 每次开始优化前将梯度置?0
        optimizer.zero_grad()
        # 误差反向传播
        loss.backward()
        optimizer.step()
        # 按照最小loss优化参数
        # 可视化训练结?
        LOSS_SQRT = np.sqrt(loss.data.numpy()/INITIAL_LOSS.data.numpy())
        print("Iteration : ",'%05d'%i, "\tLearningRate : {:.3e}\tLoss: {:.4e}\tRelativeError:{:.5e}".format( optimizer.param_groups[0]['lr'], loss.data.numpy(), LOSS_SQRT ))  
        '''
        %05d'%i:将整? i 格式化成一个固定宽度为5的字符串，不足的地方用零来填?
        {:.3e}：将一个浮点数以科学计数法的形式进行格式化，并保留三位小数
        '''
         # 更新最终结果
        final_iteration = i
        final_relative_error = LOSS_SQRT
        if LOSS_SQRT < PRIDICTION_TOLERANCE:
            break    # Lower than tollance break here
        if LOSS_SQRT < PRIDICTION_TOLERANCE:
            break    # Lower than tollance break here
        if i % 25 == 0: #?50次迭代执行一次操?
            # 实时预测的曲?
            plotPrid = np.reshape(prediction_real.data.numpy()[:,0],(len(y),len(x)))
            pridSurf = ax.plot_wireframe(xx_2D, yy_2D, plotPrid, color = 'red',linewidth=1, rstride=50, cstride=50)
            plt.savefig(animationPATH+'/'+str('%05d'%i)+'.png', dpi=96)
            # 清空上一次显示结?
            pridSurf.remove()
        



    # ============================ step 6/6 保存模型 ============================
    result_file = os.path.join(graphsPATH, 'training_result.txt')
    with open(result_file, 'w') as f:
        f.write(f"Final Iteration: {final_iteration}\n")
        f.write(f"Final Relative Error: {final_relative_error:.5e}\n")
    traced_script_module = torch.jit.trace(net, torch.rand(2)) #jit.trace将模型的执行流程转换为静态图
    traced_script_module.save(graphsPATH+'/'+fieldName+'.pt')
    torch.save(net.state_dict(), graphsPATH+'/'+fieldName+'.pkl')

