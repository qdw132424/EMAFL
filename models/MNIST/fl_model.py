import load_data
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import random
from heavy_ball import HeavyBallOptimizer as HeavyBallOptimizer

# Training settings
lr = 0.01 #学习率
momentum = 0.5 #动量
log_interval = 10

# Cuda settings
use_cuda = torch.cuda.is_available()
device = torch.device(  # pylint: disable=no-member
    'cuda' if use_cuda else 'cpu')


class Generator(load_data.Generator):
    """Generator for MNIST dataset."""

    # Extract MNIST data using torchvision datasets
    def read(self, path):
        self.trainset = datasets.MNIST(
            path, train=True, download=True, transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.1307,), (0.3081,))
            ]))
        self.testset = datasets.MNIST(
            path, train=False, transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.1307,), (0.3081,))
            ]))
        self.labels = list(self.trainset.classes)


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # logging.info("训练模型为CNN")
        # self.conv1 = nn.Conv2d(1, 20, 5, 1) #输入图像的通道数、经过卷积运算后输出的特征数量、卷积核大小、步长大小
        # self.conv2 = nn.Conv2d(20, 50, 5, 1)
        # self.fc1 = nn.Linear(4 * 4 * 50, 500)
        # self.fc2 = nn.Linear(500, 10)

        logging.info("训练模型为MLR")
        self.linear1 = nn.Linear(784, 10)

    def forward(self, x):
        # x = F.relu(self.conv1(x))
        # x = F.max_pool2d(x, 2, 2)
        # x = F.relu(self.conv2(x))
        # x = F.max_pool2d(x, 2, 2)
        # x = x.view(-1, 4 * 4 * 50)
        # x = F.relu(self.fc1(x))
        # x = self.fc2(x)

        x = x.view([x.size()[0], -1])
        x = self.linear1(x)
        return F.log_softmax(x, dim=1)


def get_optimizer(model):
    # return optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    # return HeavyBallOptimizer(model.parameters(), lr=lr, momentum=momentum)
    return optim.NAdam(model.parameters(), lr=0.01, betas=(0.5, 0.599), eps=1e-08, weight_decay=0, momentum_decay=0.004)

def get_trainloader(trainset, batch_size):
    return torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)


def get_testloader(testset, batch_size):
    return torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=True)


def extract_weights(model):
    weights = []
    for name, weight in model.to(torch.device('cpu')).named_parameters():  # pylint: disable=no-member
        if weight.requires_grad:
            weights.append((name, weight.data))

    return weights


def load_weights(model, weights):
    updated_state_dict = {}
    for name, weight in weights:
        updated_state_dict[name] = weight

    model.load_state_dict(updated_state_dict, strict=False)

#本地迭代之前的PSO算法
def PSO_iteration(x_model, v_model, pbest_model, gbest_model, w, c1, c2):
    x_weights = extract_weights(x_model)
    v_weights = extract_weights(v_model)
    # Scale the tensors within [-0.001, 0.001] range
    scaling_factor = 0.001
    for char, tensor in v_weights:
        tensor.mul_(scaling_factor)  # Scale the tensor in-place
        tensor.clamp_(-scaling_factor, scaling_factor)  # Clamp the tensor values to the desired range
    pbest_weights = extract_weights(pbest_model)
    gbest_weights = extract_weights(gbest_model)
    # 创建两个新的list来存储相加后x和v的结果
    x_weights_result_list, v_weights_result_list = [], []
    # 遍历两个list中的tuple，并进行tensor相加减操作
    for (str1, tensor1), (str2, tensor2), (str3, tensor3), (str4, tensor4) in zip(x_weights, v_weights, pbest_weights, gbest_weights):
        # 确保tuple中的str相同
        assert str1 == str2 == str3 == str4, "The strings in tuples must be the same."
        #进行PSO的核心算法
        added1_tensor = w*tensor2 + c1*random.random()*(tensor3 - tensor1) + c2*random.random()*(tensor4 - tensor1)
        added2_tensor = added1_tensor + tensor1
        # 将结果添加到新的list中
        x_weights_result_list.append((str1, added2_tensor))
        v_weights_result_list.append((str1, added1_tensor))
    return x_weights_result_list, v_weights_result_list


# 定义3个个函数来计算两个list含两个tuple,tuple含一个str和tensor的差值的二范数
# 以及单纯的两个list各含两个tensor的对应差值的二范数
def calculate_norm1(tensor1, tensor2):
    # 将tensor转移到CPU上
    tensor1 = tensor1.to(device)
    tensor2 = tensor2.to(device)
    difference = tensor1 - tensor2
    return torch.norm(difference)

def calculate_norm2(x,y):
    # 初始化一个变量来存储二范数的总和
    total_norm = 0.0
    # 使用循环逐个处理list1和list2中的元素
    for tuple1, tuple2 in zip(x, y):
        # 获取tensor
        tensor1 = tuple1[1]
        tensor2 = tuple2[1]
        # 计算二范数并加到总和中
        total_norm += calculate_norm1(tensor1, tensor2)
    return total_norm

def calculate_norm3(x,y):
    # 初始化一个变量来存储二范数的总和
    total_norm = 0.0
    # 使用循环逐个处理list1和list2中的元素
    for tensor1, tensor2 in zip(x, y):
        # 计算二范数并加到总和中
        total_norm += calculate_norm1(tensor1, tensor2)
    return total_norm

def train(model, trainloader, optimizer, epochs, v_model, pbest_model, gbest_model, w, c1, c2):
    #先进行30次PSO的计算
    for i in range(30):
        x_result_list, v_result_list = PSO_iteration(model, v_model, pbest_model, gbest_model, w, c1, c2)
        load_weights(model, x_result_list)
        load_weights(v_model, v_result_list)
        for batch_id, (image, label) in enumerate(trainloader):
            image, label = image.to(device), label.to(device)
            ##比较当前输出和pbest
            model.to(device)
            pbest_model.to(device)
            output1 = model(image)
            output2 = pbest_model(image)
            loss1 = F.nll_loss(output1, label)
            loss2 = F.nll_loss(output2, label)

        if loss1 < loss2:
            # 将model的tensor重新赋值构成一个新的list,然后再用改list变成新的pbest,
            # 这样做的原因就是直接复赋值的话，下次迭代两者都变，很奇怪，但没找到原因
            temp = extract_weights(model)
            # 提取列表中每个tuple的第二个元素（Tensor）
            tensors = [item[1] for item in temp]
            # 创建一个新的List，使用提取的Tensor构造新的tuple，并保持形状和原始List一样
            new_list = [(item[0], tensor.clone()) for item, tensor in zip(temp, tensors)]
            load_weights(pbest_model, new_list)

    for epoch in range(1, epochs + 1):
        # 形成新的x和v用于新的PSO计算，x表示model
        model.to(device)
        model.train()
        pbest_model.to(device)
        pbest_model.train()
        for batch_id, (image, label) in enumerate(trainloader):
            image, label = image.to(device), label.to(device)
            optimizer.zero_grad()
            ##比较当前输出和pbest
            output1 = model(image)
            output2 = pbest_model(image)
            loss1 = F.nll_loss(output1, label)
            loss2 = F.nll_loss(output2, label)
            loss1.backward()
            optimizer.step()
            if batch_id % log_interval == 0:
                logging.debug('Epoch: [{}/{}]\tLoss: {:.6f}'.format(
                    epoch, epochs, loss1.item()))
        if epoch==1:
            # 记录最开始的梯度和本地损失
            first_gradients = []
            x_i = extract_weights(model)
            for param in model.parameters():
                first_gradients.append(param.grad)
            loss_i = loss1
        if epoch==epochs:
            # 记录最后的梯度和本地损失
            last_gradients = []
            x_l = extract_weights(model)
            for param in model.parameters():
                last_gradients.append(param.grad)
            loss_l = loss1
        if loss1<loss2:
            # 将model的tensor重新赋值构成一个新的list,然后再用改list变成新的pbest,
            # 这样做的原因就是直接复赋值的话，下次迭代两者都变，很奇怪，但没找到原因
            temp = extract_weights(model)
            # 提取列表中每个tuple的第二个元素（Tensor）
            tensors = [item[1] for item in temp]
            # 创建一个新的List，使用提取的Tensor构造新的tuple，并保持形状和原始List一样
            new_list = [(item[0], tensor.clone()) for item, tensor in zip(temp, tensors)]
            load_weights(pbest_model, new_list)
    temp_model = calculate_norm2(x_l, x_i)
    temp_loss = torch.norm(loss_l - loss_i)#计算loss的二范数
    temp_gradient = calculate_norm3(last_gradients, first_gradients)
    Diff_loss = temp_loss / temp_model
    Diff_gradient = temp_gradient / temp_model
    # return Diff_loss, Diff_gradient, 1-loss_l.item(), last_gradients
    return Diff_loss, Diff_gradient, last_gradients


# def train(model, trainloader, optimizer, epochs, v_model, pbest_model, gbest_model, w, c1, c2):
#     #用于计算刚传进来的全局模型对于本地函数的梯度和损失，以及进行本地参数更新后对于本地函数的梯度和损失
#     for epoch in range(1, epochs + 1):
#         x_result_list, v_result_list = PSO_iteration(model, v_model, pbest_model, gbest_model, w, c1, c2)
#         # 形成新的x和v用于新的PSO计算，x表示model
#         load_weights(model, x_result_list)
#         load_weights(v_model, v_result_list)
#         model.to(device)
#         model.train()
#         pbest_model.to(device)
#         pbest_model.train()
#         for batch_id, (image, label) in enumerate(trainloader):
#             image, label = image.to(device), label.to(device)
#             optimizer.zero_grad()
#             ##比较当前输出和pbest
#             output1 = model(image)
#             output2 = pbest_model(image)
#             loss1 = F.nll_loss(output1, label)
#             loss2 = F.nll_loss(output2, label)
#             loss1.backward()
#             loss2.backward()
#             optimizer.step()
#             if batch_id % log_interval == 0:
#                 logging.debug('Epoch: [{}/{}]\tLoss: {:.6f}'.format(
#                     epoch, epochs, loss1.item()))
#         if epoch==1:
#             # 记录最开始的梯度和本地损失
#             first_gradients = []
#             x_i = extract_weights(model)
#             for param in model.parameters():
#                 first_gradients.append(param.grad)
#             loss_i = loss1
#         if epoch==epochs:
#             # 记录最后的梯度和本地损失
#             last_gradients = []
#             x_l = extract_weights(model)
#             for param in model.parameters():
#                 last_gradients.append(param.grad)
#             loss_l = loss1
#         if loss1<loss2:
#             # 将model的tensor重新赋值构成一个新的list,然后再用改list变成新的pbest,
#             # 这样做的原因就是直接复赋值的话，下次迭代两者都变，很奇怪，但没找到原因
#             temp = extract_weights(model)
#             # 提取列表中每个tuple的第二个元素（Tensor）
#             tensors = [item[1] for item in temp]
#             # 创建一个新的List，使用提取的Tensor构造新的tuple，并保持形状和原始List一样
#             new_list = [(item[0], tensor.clone()) for item, tensor in zip(temp, tensors)]
#             load_weights(pbest_model, new_list)
#     temp_model = calculate_norm2(x_l, x_i)
#     temp_loss = torch.norm(loss_l - loss_i)#计算loss的二范数
#     temp_gradient = calculate_norm3(last_gradients, first_gradients)
#     Diff_loss = temp_loss / temp_model
#     Diff_gradient = temp_gradient / temp_model
#     # return Diff_loss, Diff_gradient, 1-loss_l.item(), last_gradients
#     return Diff_loss, Diff_gradient, last_gradients

#此处是特意在全部训练集上用来比较寻找gbest的
def global_get_trainloader(trainset):
    return torch.utils.data.DataLoader(trainset, shuffle=True)

def global_train_accuracy(model, trainloader):
    model.to(device)
    model.eval()
    test_loss = 0
    correct = 0
    total = len(trainloader.dataset)
    with torch.no_grad():
        for image, label in trainloader:
            image, label = image.to(device), label.to(device)
            output = model(image)
            # sum up batch loss
            test_loss += F.nll_loss(output, label, reduction='sum').item()
            # get the index of the max log-probability
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(label.view_as(pred)).sum().item()

    accuracy = correct / total
    logging.debug('Accuracy: {:.2f}%'.format(100 * accuracy))
    return accuracy


def test(model, testloader):
    model.to(device)
    model.eval()
    test_loss = 0
    correct = 0
    total = len(testloader.dataset)
    with torch.no_grad():
        for image, label in testloader:
            image, label = image.to(device), label.to(device)
            output = model(image)
            # sum up batch loss
            test_loss += F.nll_loss(output, label, reduction='sum').item()
            # get the index of the max log-probability
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(label.view_as(pred)).sum().item()

    accuracy = correct / total
    logging.debug('Accuracy: {:.2f}%'.format(100 * accuracy))

    return accuracy
