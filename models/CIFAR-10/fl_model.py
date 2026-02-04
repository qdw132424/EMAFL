import load_data
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms

# Training settings
lr = 0.01
momentum = 0.5
log_interval = 10

# Cuda settings
use_cuda = torch.cuda.is_available()
device = torch.device(  # pylint: disable=no-member
    'cuda' if use_cuda else 'cpu')


class Generator(load_data.Generator):
    """Generator for CIFAR-10 dataset."""

    # Extract CIFAR-10 data using torchvision datasets
    def read(self, path):
        self.trainset = datasets.CIFAR10(
            path, train=True, download=True, transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ]))
        self.testset = datasets.CIFAR10(
            path, train=False, transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ]))
        self.labels = list(self.trainset.classes)


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def get_optimizer(model):
    # return optim.SGD(model.parameters(), lr=lr, momentum=momentum)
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
def PSO_iteration(x_model, v_model, pbest_model, gbest_model, w, c1, c2,):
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
    F.nll_loss = nn.CrossEntropyLoss()
    # 先进行30次PSO的计算
    for i in range(30):
        x_result_list, v_result_list = PSO_iteration(model, v_model, pbest_model, gbest_model, w, c1, c2)
        load_weights(model, x_result_list)
        load_weights(v_model, v_result_list)
        for batch_id, data in enumerate(trainloader):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            ##比较当前输出和pbest
            model.to(device)
            pbest_model.to(device)
            output1 = model(inputs)
            output2 = pbest_model(inputs)
            loss1 = F.nll_loss(output1, labels)
            loss2 = F.nll_loss(output2, labels)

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
        for batch_id, data in enumerate(trainloader):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            ##比较当前输出和pbest
            output1 = model(inputs)
            output2 = pbest_model(inputs)
            loss1 = F.nll_loss(output1, labels)
            loss2 = F.nll_loss(output2, labels)
            loss1.backward()
            optimizer.step()
            if batch_id % log_interval == 0:
                logging.debug('Epoch: [{}/{}]\tLoss: {:.6f}'.format(
                    epoch, epochs, loss1.item()))
        if epoch == 1:
            # 记录最开始的梯度和本地损失
            first_gradients = []
            x_i = extract_weights(model)
            for param in model.parameters():
                first_gradients.append(param.grad)
            loss_i = loss1
        if epoch == epochs:
            # 记录最后的梯度和本地损失
            last_gradients = []
            x_l = extract_weights(model)
            for param in model.parameters():
                last_gradients.append(param.grad)
            loss_l = loss1
        if loss1 < loss2:
            # 将model的tensor重新赋值构成一个新的list,然后再用改list变成新的pbest,
            # 这样做的原因就是直接复赋值的话，下次迭代两者都变，很奇怪，但没找到原因
            temp = extract_weights(model)
            # 提取列表中每个tuple的第二个元素（Tensor）
            tensors = [item[1] for item in temp]
            # 创建一个新的List，使用提取的Tensor构造新的tuple，并保持形状和原始List一样
            new_list = [(item[0], tensor.clone()) for item, tensor in zip(temp, tensors)]
            load_weights(pbest_model, new_list)
    temp_model = calculate_norm2(x_l, x_i)
    temp_loss = torch.norm(loss_l - loss_i)  # 计算loss的二范数
    temp_gradient = calculate_norm3(last_gradients, first_gradients)
    Diff_loss = temp_loss / temp_model
    Diff_gradient = temp_gradient / temp_model
    # return Diff_loss, Diff_gradient, 1-loss_l.item(), last_gradients
    return Diff_loss, Diff_gradient, last_gradients

#原先的损失函数部分代码
# def train(model, trainloader, optimizer, epochs):
#     model.to(device)
#     model.train()
#     criterion = nn.CrossEntropyLoss()
#
#     for epoch in range(1, epochs + 1):
#         for batch_id, data in enumerate(trainloader):
#             # get the inputs; data is a list of [inputs, labels]
#             inputs, labels = data
#             inputs, labels = inputs.to(device), labels.to(device)
#
#             # zero the parameter gradients
#             optimizer.zero_grad()
#
#             # forward + backward + optimize
#             outputs = model(inputs)
#             loss = criterion(outputs, labels)
#             loss.backward()
#             optimizer.step()
#
#             if batch_id % log_interval == 0:
#                 logging.debug('Epoch: [{}/{}]\tLoss: {:.6f}'.format(
#                     epoch, epochs, loss.item()))


def test(model, testloader):
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(  # pylint: disable=no-member
                outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    logging.debug('Accuracy: {:.2f}%'.format(100 * accuracy))

    return accuracy
