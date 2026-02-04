import logging
import torch
import torch.nn as nn
import torch.optim as optim
import random
import math
import sys
import time
from server import server

class Client(object):
    """Simulated federated learning client."""

    def __init__(self, client_id):
        self.client_id = client_id

    def set_wireless_PSO_parameters_initial(self, wireless_para, dis, bondwidth, tau):
        import fl_model
        self.f = random.uniform(wireless_para[1], wireless_para[0])
        self.p = random.uniform(wireless_para[3], wireless_para[2])
        self.h = bondwidth
        self.H = wireless_para[6]
        self.N0 = wireless_para[7]
        self.e0 = wireless_para[8]
        self.coe = pow(10, -27)
        self.gain = 128.1 + 37.6 * math.log(dis / 1000, 10)
        # temp = 1 + (self.gain * self.p) / (self.h * self.H * self.N0 * pow(10, 6))
        # self.rate = self.h * self.H * pow(10, 6) * math.log(temp, 2)
        self.cmp_energy = 0
        self.cmp_time = 0
        self.com_energy = 0
        self.com_time = 0
        self.dataset_ratio = 0
        self.tau = tau
        #PSO相关参数
        # self.w = 0.4
        # self.c1 = 0.3
        # self.c2 = 0.3
        self.w = 0.8
        self.c1 = 1.5
        self.c2 = 1.5
        self.v_model = fl_model.Net()
        self.pbest_model = fl_model.Net()
        # 初始化v提取列表中Tensor的形状
        tensor_shapes = [item[1].shape for item in fl_model.extract_weights(self.v_model)]
        # 生成具有相同形状的随机数张量，并与原列表的str元素保持形式一致
        random_list = [(item[0], torch.rand(shape)/5-0.1) for item, shape in zip(fl_model.extract_weights(self.v_model), tensor_shapes)]
        fl_model.load_weights(self.v_model, random_list)
        # 定义控制算法的相关参数
        self.rho = 0
        self.lipschitz = 0
        self.delt = 0
        self.acc = 0
        self.gradient = []

    def __repr__(self):
        return 'Client #{}: {} samples in labels: {}'.format(
            self.client_id, len(self.data), set([label for _, label in self.data]))

    # Set non-IID data configurations
    def set_bias(self, pref, bias):
        self.pref = pref
        self.bias = bias

    def set_shard(self, shard):
        self.shard = shard

    # Server interactions
    def download(self, argv):
        # Download from the server.
        try:
            return argv.copy()
        except:
            return argv

    def upload(self, argv):
        # Upload to the server
        try:
            return argv.copy()
        except:
            return argv

    # Federated learning phases
    def set_data(self, data, config, Temp):
        # Extract from config
        do_test = self.do_test = config.clients.do_test
        test_partition = self.test_partition = config.clients.test_partition

        # Download data
        self.data = self.download(data)

        # Extract trainset, testset (if applicable)
        data = self.data
        if do_test:  # Partition for testset if applicable
            self.trainset = data[:int(len(data) * (1 - test_partition))]
            self.testset = data[int(len(data) * (1 - test_partition)):]
        else:
            self.trainset = data

        self.dataset_ratio = len(data) / Temp

    def configure(self, config):
        import fl_model  # pylint: disable=import-error
        # Extract from config
        model_path = self.model_path = config.paths.model
        # Download from server
        config = self.download(config)

        # Extract machine learning task from config
        self.task = config.fl.task
        self.epochs = config.fl.epochs
        self.batch_size = config.fl.batch_size

        # Download most recent global model and gbest_model
        path = model_path + '/global'
        # self.model = fl_model.Net()
        # self.model.load_state_dict(torch.load(path))
        # self.model.eval()
        # self.gbest_model = fl_model.Net()
        # self.gbest_model.load_state_dict(torch.load(path))
        # self.gbest_model.eval()
        # self.model = fl_model.Net()
        self.model = fl_model.Net()
        self.model.load_state_dict(torch.load(path))
        self.model.eval()
        self.gbest_model = fl_model.Net()
        # self.gbest_model = fl_model.Net()
        self.gbest_model.load_state_dict(torch.load(path))
        self.gbest_model.eval()
        # Create optimizer
        self.optimizer = fl_model.get_optimizer(self.model)

    def run(self):
        # Perform federated learning task
        return {
            "train": self.train()
        }[self.task]

    def get_report(self):
        # Report results to server.
        return self.upload(self.report)

    # Machine learning tasks
    def train(self):
        import fl_model  # pylint: disable=import-error
        temp = 1 + (self.gain * self.p) / (self.h * self.H * self.N0 * pow(10, 6))
        self.rate = self.h * self.H * pow(10, 6) * math.log(temp, 2)
        logging.info('Training on client #{}'.format(self.client_id))
        # self.dataset_ratio = server.total_size(self.trainset) / self.Datasize
        ## 计算能耗和计算时间,包括单次和多次的
        self.cmp_energy = self.coe*sys.getsizeof(self.trainset) * 8 * self.e0 * pow(self.f * pow(10, 9), 2) * math.ceil(self.tau * self.epochs)
        self.cmp_time = self.e0 * sys.getsizeof(self.trainset) * 8 * math.ceil(self.tau * self.epochs) / (self.f * pow(10, 9))
        self.cmp_energy_single = self.coe * sys.getsizeof(self.trainset) * 8 * self.e0 * pow(self.f * pow(10, 9), 2)
        self.cmp_time_single = self.e0 * sys.getsizeof(self.trainset) * 8  / (self.f * pow(10, 9))
        # Perform model training
        trainloader = fl_model.get_trainloader(self.trainset, self.batch_size)

        #测试了用训练的误差作为每次训练的精度效果很差
        self.rho, self.lipschitz, self.gradient = fl_model.train(self.model, trainloader,
                  self.optimizer,math.ceil(self.tau * self.epochs),
                  self.v_model, self.pbest_model, self.gbest_model, self.w, self.c1, self.c2)

        logging.info('本地迭代次数tau为#{}'.format(math.ceil(self.tau * self.epochs)))
        # Extract model weights and biases, 包括本地迭代的最后一次和pbest
        self.weights = fl_model.extract_weights(self.model)
        self.pbest_weights = fl_model.extract_weights(self.pbest_model)

        ## 传输能耗和传输时间，包括单次和多次的
        self.com_energy = sys.getsizeof(self.weights) * 8 * self.p / self.rate
        self.com_time = sys.getsizeof(self.weights) * 8 / self.rate

        # Generate report for server
        self.report = Report(self)
        self.report.tau = self.tau
        self.report.dataset_ratio = self.dataset_ratio
        self.report.rho = self.rho
        self.report.lipschitz = self.lipschitz
        # self.report.accuracy = self.accuracy
        self.report.gradient = self.gradient
        self.report.weights = self.weights
        self.report.pbest_weights = self.pbest_weights
        self.report.time_consumption = self.cmp_time + self.com_time
        self.report.energy_consumption = self.cmp_energy + self.com_energy
        #计算总的时间消耗
        self.report.total_time = self.report.total_time + self.report.time_consumption

        # Perform model testing if applicable
        if self.do_test:
            testloader = fl_model.get_testloader(self.testset, 1000)
            self.report.accuracy = fl_model.test(self.model, testloader)

        return (self.client_id, self.report)


    def test(self):
        # Perform model testing
        raise NotImplementedError

    def calculate(self):
        # 在训练阶段和收敛阶段进入下一次的本地迭代前对client的计算时间和通信时间总和进行计算，比较谁最先到达服务器
        temp = 1 + (self.gain * self.p) / (self.h * self.H * self.N0 * pow(10, 6))
        self.cmp_time = self.e0 * sys.getsizeof(self.trainset) * 8 * math.ceil(self.tau * self.epochs) / (self.f * pow(10, 9))
        self.rate = self.h * self.H * pow(10, 6) * math.log(temp, 2)
        #暂时用聚合后的全局权重来计算通信时间
        self.com_time = sys.getsizeof(self.weights) * 8 / self.rate
        self.total_time = self.cmp_time + self.com_time
        return self.total_time

    # Simulate the mobile edge devices
    def set_wireless_tau_parameters(self, wireless_para, dis, bondwidth, tau):
        self.f = random.uniform(wireless_para[1], wireless_para[0])
        self.p = random.uniform(wireless_para[3], wireless_para[2])
        self.h = bondwidth
        self.gain = 128.1 + 37.6 * math.log(dis / 1000, 10)
        self.tau = tau

class Report(object):
    """Federated learning client report."""

    def __init__(self, client):
        self.client_id = client.client_id
        self.num_samples = len(client.data)
        self.weights = None
        self.time_consumption = None
        self.energy_consumption = None
        self.total_time = 0
        #用于第三阶段的计算
        self.model_weight = 0