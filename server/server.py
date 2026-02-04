import client
import load_data
import logging
import numpy as np
import pickle
import random
import math
import time
import matplotlib.pyplot as plt
import sys
import torch
from threading import Thread
from scipy.optimize import minimize
import utils.dists as dists  # pylint: disable=no-name-in-module

##用于计算字典的内存大小的函数
from sys import getsizeof, stderr
from itertools import chain
from collections import deque
def total_size(o, handlers={}, verbose=False):
    """ Returns the approximate memory footprint an object and all of its contents.
    Automatically finds the contents of the following builtin containers and
    their subclasses:  tuple, list, deque, dict, set and frozenset.
    To search other containers, add handlers to iterate over their contents:
        handlers = {SomeContainerClass: iter,
                    OtherContainerClass: OtherContainerClass.get_elements}
    """
    dict_handler = lambda d: chain.from_iterable(d.items())
    all_handlers = {tuple: iter,
                    list: iter,
                    deque: iter,
                    dict: dict_handler,
                    set: iter,
                    frozenset: iter,
                    }
    all_handlers.update(handlers)  # user handlers take precedence
    seen = set()  # track which object id's have already been seen
    default_size = getsizeof(0)  # estimate sizeof object without __sizeof__

    def sizeof(o):
        if id(o) in seen:  # do not double count the same object
            return 0
        seen.add(id(o))
        s = getsizeof(o, default_size)

        if verbose:
            print(s, type(o), repr(o), file=stderr)

        for typ, handler in all_handlers.items():
            if isinstance(o, typ):
                s += sum(map(sizeof, handler(o)))
                break
        return s
    return sizeof(o)

# 产生半径为500，圆心为（0，0）的环形网络区域
def getRandomPointInCircle(num, radius, centerx, centery):
    samplePoint = []
    dis = []
    for i in range(num):
        theta = random.random() * 2 * np.pi
        r = random.uniform(0, radius ** 2)
        x = math.cos(theta) * (r ** 0.5) + centerx
        y = math.sin(theta) * (r ** 0.5) + centery
        d = pow((pow(x - centerx, 2) + pow(y - centerx, 2)), 0.5)
        samplePoint.append(((x), (y)))
        dis.append(d)
        plt.plot(x, y, '*', color="blue")
    return dis

##用来保存数据的
def text_save(filename, data):#filename为写入CSV文件的路径，data为要写入数据列表.
    file = open(filename,'a')
    for i in range(len(data)):
        s = str(data[i]).replace('[','').replace(']','')#去除[],这两行按数据不同，可以选择
        s = s.replace("'",'').replace(',','') +'\n'   #去除单引号，逗号，每行末尾追加换行符
        file.write(s)
    file.close()
    print("保存成功")

##用来生成总和amount，数量为num且均值amount/num，方差为sigma的随机数,主要是生成给定值的带宽
def generate_bandwidth(amount, num, mu, sigma):
    list1 = []
    num2 = num
    for i in range(0,num):
        if num2 != 1:                    # 除了最后一个随机数，其余随机数的生成规则
            isnotpos = True
            while isnotpos:              # 循环，当生成的随机数小于0或者剩余总额小于0时重新生成随机数
                a = random.normalvariate(mu,sigma)
                if a > 0:
                    if (amount - a) > 0:
                        isnotpos = False
            list1.append(a)
            amount = amount - a
            num2 = num2 - 1
        else:                         # 最后一个随机数就等于最后剩余的总额
            a = amount
            list1.append(a)
    return list1

##用来获取list中最大或最小的n个数及其索引
# def top_k_min_max(num_list, n):
    # 求list前n个最大值
    # n %= len(num_list)
    # pad = min(num_list) - 1  # 最小值填充
    # topn_list = []
    # for i in range(n):
    #     topn_list.append(max(num_list))
    #     max_idx = num_list.index(max(num_list))  # 找最大值索引
    #     num_list[max_idx] = pad  # 最大值填充
    #     return topn_list

    # 求list前n个最小值
    # n %= len(num_list)
    # pad = max(num_list) + 1  # 最小值填充
    # topn_list = []
    # for i in range(n):
    #     topn_list.append(min(num_list))
    #     min_idx = num_list.index(min(num_list))  # 找最小值索引
    #     num_list[min_idx] = pad  # 最大值填充
    # return topn_list

class Server(object):
    """Basic federated learning server."""

    def __init__(self, config):
        self.config = config

    # Set up server
    def boot(self):
        logging.info('Booting {} server...'.format(self.config.server))
        model_path = self.config.paths.model
        total_clients = self.config.clients.total

        # Add fl_model to import path
        sys.path.append(model_path)

        # Set up simulated server
        self.load_data()
        self.load_model()
        self.make_clients(total_clients)


    def load_data(self):
        import fl_model  # pylint: disable=import-error
        # Extract config for loaders
        config = self.config

        # Set up data generator
        generator = fl_model.Generator()

        # Generate data
        data_path = self.config.paths.data
        data = generator.generate(data_path)
        labels = generator.labels

        logging.info('Dataset size: {}'.format(
            sum([len(x) for x in [data[label] for label in labels]])))
        logging.debug('Labels ({}): {}'.format(
            len(labels), labels))

        # Set up data loader
        self.loader = {
            'basic': load_data.Loader(config, generator),
            'bias': load_data.BiasLoader(config, generator),
            'shard': load_data.ShardLoader(config, generator)
        }[self.config.loader]

        logging.info('Loader: {}, IID: {}'.format(
            self.config.loader, self.config.data.IID))

    def load_model(self):
        import fl_model  # pylint: disable=import-error
        model_path = self.config.paths.model
        model_type = self.config.model

        logging.info('Model: {}'.format(model_type))

        # Set up global model and gbest
        self.model = fl_model.Net()
        self.gbest_model = self.model
        self.save_model(self.model, model_path)
        self.save_model(self.gbest_model, model_path)

        # Extract flattened weights (if applicable)
        if self.config.paths.reports:
            self.saved_reports = {}
            self.save_reports(0, [])  # Save initial model

    def make_clients(self, num_clients):
        IID = self.config.data.IID
        labels = self.loader.labels
        loader = self.config.loader
        loading = self.config.data.loading
        ##加载无线参数
        f_max = self.config.wireless_parameters.f_max
        f_min = self.config.wireless_parameters.f_min
        p_max = self.config.wireless_parameters.p_max
        p_min = self.config.wireless_parameters.p_min
        h_mu = self.config.wireless_parameters.h_mu
        h_var = self.config.wireless_parameters.h_var
        H = self.config.wireless_parameters.H
        N0 = self.config.wireless_parameters.N0
        e0 = self.config.wireless_parameters.e0
        self.Time_resource = self.config.wireless_parameters.Time_resource[0]
        self.Energy_resource = self.config.wireless_parameters.Energy_resource[0]
        self.Remain_time_resource = self.Time_resource
        self.Remain_energy_resource = self.Energy_resource
        #计算每次的时间消耗，方便计算\tau^n的时候取max
        self.record_each_round_time_consumption = []

        self.wireless_para = [f_max, f_min, p_max, p_min, h_mu, h_var, H, N0, e0]

        ##生成100个半径500以内的随机数和带宽比率等于1的100client对应的带宽比率
        self.Dis = getRandomPointInCircle(self.config.clients.total, 500, 0, 0)
        self.bondwidth = generate_bandwidth(1, self.config.clients.total, h_mu, h_var)
        # # 初始化列表个数计数器为0
        # Datasize = 0
        # # 遍历字典中的每个值（即列表），并累加列表的个数
        # for value in (self.loader.trainset).values():
        #     Datasize += len(value)
        self.Temp = [] #用来存储整个数据集大小的，因为实际过程中采用的不一定是所以的数据，所以要记录实际的
        self.k = 0 #用来计算客户端数据比例时的计数值
        self.flag = 0
        self.Datasize = 0
        ##初始化每个设备的本地迭代比例为1,tau值得范围为(0,1]，真正的本地迭代次数为tau*epochs
        self.tau = []
        for i in range(self.config.clients.total):
            a = 1
            self.tau.append(a)

        if not IID:  # Create distribution for label preferences if non-IID
            dist = {
                "uniform": dists.uniform(num_clients, len(labels)),
                "normal": dists.normal(num_clients, len(labels))
            }[self.config.clients.label_distribution]
            random.shuffle(dist)  # Shuffle distribution
        # Make simulated clients
        clients = []
        for client_id in range(num_clients):
            # Create new client
            new_client = client.Client(client_id)
            # 赋予初始的无线参数
            # new_client.set_wireless_PSO_parameters_initial(self.wireless_para, self.Dis[client_id], self.bondwidth[client_id], tau[client_id], Datasize)
            new_client.set_wireless_PSO_parameters_initial(self.wireless_para, self.Dis[client_id], self.bondwidth[client_id], self.tau[client_id])
            if not IID:  # Configure clients for non-IID data
                if self.config.data.bias:
                    # Bias data partitions
                    bias = self.config.data.bias
                    # Choose weighted random preference
                    pref = random.choices(labels, dist)[0]

                    # Assign preference, bias config
                    new_client.set_bias(pref, bias)
                elif self.config.data.shard:
                    # Shard data partitions
                    shard = self.config.data.shard

                    # Assign shard config
                    new_client.set_shard(shard)

            clients.append(new_client)

        logging.info('Total clients: {}'.format(len(clients)))

        if loader == 'bias':
            logging.info('Label distribution: {}'.format(
                [[client.pref for client in clients].count(label) for label in labels]))

        if loading == 'static':
            if loader == 'shard':  # Create data shards
                self.loader.create_shards()

            # Send data partition to all clients
            [self.set_client_data(client) for client in clients]

        self.clients = clients

    # Run federated learning
    def run(self):
        Q_value, Accuracy, Time_consumption, Energy_consumption, Accumulated_time_consumption, Accumulated_energy_consumption, Accumulated_elapsed_time = [], [], [], [], [], [], []
        accuracy, accumulated_time_consumption, accumulated_energy_consumption, accumulated_elapsed_time = 0, 0, 0, 0
        rounds = self.config.fl.rounds
        self.epochs = self.config.fl.epochs
        target_accuracy = self.config.fl.target_accuracy
        reports_path = self.config.paths.reports

        if target_accuracy:
            logging.info('Training: {} rounds or {}% accuracy\n'.format(
                rounds, 100 * target_accuracy))
        else:
            logging.info('Training: {} rounds\n'.format(rounds))


        # Perform rounds of federated learning
        for round in range(1, rounds + 1):
            # 记录开始时间
            start_time = time.time()

            logging.info('**** Round {}/{} ****'.format(round, rounds))
            # Run the federated learning round
            q_value, accuracy, time_consumption, energy_consumption = self.round()
            accumulated_time_consumption = accumulated_time_consumption + time_consumption
            accumulated_energy_consumption = accumulated_energy_consumption + energy_consumption

            # 对每次得到的q_value, 精度和资源消耗情况进行记录
            Q_value.append(q_value)
            Accuracy.append(accuracy)
            Time_consumption.append(time_consumption)
            Energy_consumption.append(energy_consumption)
            Accumulated_time_consumption.append(accumulated_time_consumption)
            Accumulated_energy_consumption.append(accumulated_energy_consumption)

            # 记录结束时间
            end_time = time.time()
            # 计算 wall-clock time
            elapsed_time = end_time - start_time
            accumulated_elapsed_time = accumulated_elapsed_time + elapsed_time
            Accumulated_elapsed_time.append(accumulated_elapsed_time)

            # Break loop when target accuracy is met
            if target_accuracy and (accuracy > target_accuracy) or (self.Remain_time_resource < 0) or (self.Remain_energy_resource < 0):
                logging.info('训练停止.')
                break

        if reports_path:
            with open(reports_path, 'wb') as f:
                pickle.dump(self.saved_reports, f)
            logging.info('Saved reports: {}'.format(reports_path))

        file = open("Q_value.txt", 'w').close()
        text_save('Q_value.txt', Q_value)
        file = open("Accuracy.txt", 'w').close()
        text_save('Accuracy.txt', Accuracy)
        file = open("Time_consumption.txt", 'w').close()
        text_save('Time_consumption.txt', Time_consumption)
        file = open("Energy_consumption.txt", 'w').close()
        text_save('Energy_consumption.txt', Energy_consumption)
        file = open("Accumulated_time_consumption.txt", 'w').close()
        text_save('Accumulated_time_consumption.txt', Accumulated_time_consumption)
        file = open("Accumulated_energy_consumption.txt", 'w').close()
        text_save('Accumulated_energy_consumption.txt', Accumulated_energy_consumption)
        file = open("Accumulated_elapsed_time.txt", 'w').close()
        text_save('Accumulated_elapsed_time.txt', Accumulated_elapsed_time)


    # FL训练过程
    def round(self):
        # Select clients to participate in the round

        sample_clients = self.selection()

        # Configure sample clients
        self.configuration(sample_clients)

        # Run clients using multithreading for better parallelism
        threads = [Thread(target=client.run) for client in sample_clients]
        [t.start() for t in threads]
        [t.join() for t in threads]

        q_value, accuracy, time_consumption, energy_consumption = self.compute_update(sample_clients)


        return q_value, accuracy, time_consumption, energy_consumption

    #随机客户端选择过程
    # def selection(self):
    #     # Select devices to participate in round
    #     sample_clients = [client for client in self.clients]
    #     return sample_clients

    def selection(self):
        # Select devices to participate in round
        clients_per_round = self.config.clients.per_round

        # Select clients randomly
        sample_clients = [client for client in random.sample(
            self.clients, clients_per_round)]

        return sample_clients

    def configuration(self, sample_clients):
        loader_type = self.config.loader
        loading = self.config.data.loading

        if loading == 'dynamic':
            # Create shards if applicable
            if loader_type == 'shard':
                self.loader.create_shards()

        #提取每个客户端的数据集
        for client in sample_clients:
            if loading == 'dynamic':
                self.set_client_data(client)  # Send data partition to client

        if self.flag == 0:
            #为了得到各客户端数据占总数据的比例
            total_elements = 0
            # 遍历main_list并累加每个子列表的元素个数
            for sublist in self.Temp:
                total_elements += len(sublist)
            self.Datasize = total_elements

        for client in sample_clients:
            # Send data to client
            client.set_data(self.Temp[self.k], self.config, self.Datasize)
            # Continue configuraion on client
            client.configure(self.config)
            self.k = self.k + 1
            if self.k == self.config.clients.total:
               self.k = 0
        self.flag = self.flag + 1
        ##原先用的就是下面这行代码，但为了方便计算每个客户端数据占全局数据的大小才写了上面的代码
        # Configure selected clients for federated learning task
        # for client in sample_clients:
        #     if loading == 'dynamic':
        #         self.set_client_data(client)  # Send data partition to client
        #     # Extract config for client
        #     config = self.config
        #     # Continue configuraion on client
        #     client.configure(config)

    def reporting(self, sample_clients):
        # Recieve reports from sample clients
        reports = [client.get_report() for client in sample_clients]

        logging.info('Reports recieved: {}'.format(len(reports)))
        assert len(reports) == len(sample_clients)
        return reports

    # Report aggregation
    def extract_client_updates(self, reports):
        import fl_model # pylint: disable=import-error
        # Extract baseline model weights
        baseline_weights = fl_model.extract_weights(self.model)

        # Extract weights from reports
        weights = [report.weights for report in reports]

        # Calculate updates from weights
        updates = []
        for weight in weights:
            update = []
            for i, (name, weight) in enumerate(weight):
                bl_name, baseline = baseline_weights[i]

                # Ensure correct weight is being updated
                assert name == bl_name

                # Calculate update
                delta = weight - baseline
                update.append((name, delta))
            updates.append(update)

        return updates

    def aggregation_last_local_iteration(self, weights, reports):
        weighted_sum_dict = {}
        # Num_samples = [report.num_samples for report in reports]
        # total_samples = sum([report.num_samples for report in reports])
        Num_samples_ratio = [report.dataset_ratio for report in reports]
        # 将N个小list里面的Tensor的值加权相加
        for sublist, ratio in zip(weights, Num_samples_ratio):
            for (str1, tensor1) in sublist:
                if str1 not in weighted_sum_dict:
                    # 如果当前的str在weighted_sum_dict中不存在，则初始化weighted_sum_dict中的值为tensor1乘以权重
                    weighted_sum_dict[str1] = ratio * tensor1
                else:
                    # 如果当前的str在weighted_sum_dict中已经存在，则将tensor1加权相加到对应的值上
                    weighted_sum_dict[str1] += ratio * tensor1
        # 将weighted_sum_dict中的结果转换回和小list一样的形式
        result_list = [(key, value) for key, value in weighted_sum_dict.items()]
        return result_list


    def get_gbest_model(self, pbest_weights):
        import fl_model  # pylint: disable=import-error
        # 创建一个空的大list来存储N*M个tuple
        result_list_trainset = []
        # 将N个list里面的M个tuple合并到大list中
        for key, sublist in self.loader.trainset.items():
            for tup in sublist:
                result_list_trainset.append(tup)

        for i in range(len(pbest_weights)):
            temp = fl_model.Net()
            fl_model.load_weights(temp, pbest_weights[i])
            ##测试pbest以此来得到gbest,从而方便下次广播到各个客户端
            ##以测试集为准求得的精度
            testset = self.loader.get_testset()
            batch_size = self.config.fl.batch_size
            testloader = fl_model.get_testloader(testset, batch_size)
            accuracy1 = fl_model.test(temp, testloader)
            accuracy2 = fl_model.test(self.gbest_model, testloader)
            ##以训练集为准求得的精度
            # trainset = result_list_trainset
            # trainloader = fl_model.global_get_trainloader(trainset)
            # accuracy1 = fl_model.global_train_accuracy(temp, trainloader)
            # accuracy2 = fl_model.global_train_accuracy(self.gbest_model, trainloader)
            if accuracy1 > accuracy2:
                self.gbest_model = temp

        gbest_model = fl_model.extract_weights(self.gbest_model)
        return gbest_model

    def combine(self, aggregation_result, gbest_model):
        # 将这N个小的list放在一个大的list中
        big_list = [aggregation_result, gbest_model]
        weight_ratio = [0.5, 0.5]
        # 创建一个字典来存储每个tuple对应的Tensor之和
        sum_dict1 = {}
        # 将N个小list里面的Tensor的值相加
        for sublist, ratio in zip(big_list, weight_ratio):
            for (str1, tensor1) in sublist:
                if str1 not in sum_dict1:
                    # 如果当前的str在sum_dict中不存在，则初始化sum_dict中的值为tensor1
                    sum_dict1[str1] = ratio * tensor1
                else:
                    # 如果当前的str在sum_dict中已经存在，则将tensor1加到对应的值上
                    sum_dict1[str1] += ratio * tensor1
        # 将sum_dict中的结果转换回和小list一样的形式
        result_list = [(key, value) for key, value in sum_dict1.items()]
        # Load updated weights
        return result_list
    #经计算用数据所占内存大小来计算每个客户端占全部数据的内存大小是不合理的，故而放弃这种做法
    # def accuracy_averaging(self, reports):
    #     # Get total number of samples
    #     # ratio = [report.dataset_ratio for report in reports]
    #     # Perform weighted averaging
    #     accuracy = 0
    #     for report in reports:
    #         accuracy += report.dataset_ratio * report.accuracy
    #
    #     return accuracy
    def accuracy_averaging(self, reports):
        # Get total number of samples
        # Perform weighted averaging
        accuracy = 0
        for report in reports:
            accuracy += report.accuracy * report.dataset_ratio

        return accuracy

    # 计算lipschitz_constant,rho,以及delta
    def compute_lipschitz_rho_delta(self, reports):
        lipschitz_constant, rho, delta = 0, 0, []
        gradient = []
        for report in reports:
            gradient.append([tensor * report.dataset_ratio for tensor in report.gradient])
        #将gradient乘以数据比例然后变成一个新的list
        result_list = [torch.stack(tensors).sum(dim=0) for tensors in zip(*gradient)]
        for report in reports:
            lipschitz_constant += report.lipschitz * report.dataset_ratio
            rho += report.rho * report.dataset_ratio
            delta.append(sum([torch.norm(tensors[0] - tensors[1], p=2) for tensors in zip(report.gradient, result_list)]).item())
        return lipschitz_constant.item(), rho.item(), delta

    # 定义目标函数Q(tau_values)
    def objective_function(self, tau_n_values, ratios, A, B, C, D, alpha, delta, X, eta, phi, mu, T_budget, rho, T_k_com_values):
        z_n = ((A + B) / (2 * B) * ((B + D) / 2) ** tau_n_values - (A - B) / (2 * B) * ((D - B) / 2) ** np.round(
            tau_n_values) - 1) * (alpha * delta) / C
        Y = np.sum(ratios * z_n)
        Z = np.sum(ratios * tau_n_values)
        Q_value = np.sqrt((X * np.max(T_k_com_values)) / (eta * phi * mu ** 2 * Z * T_budget) + (rho * Y) / (eta * phi * mu ** 2 * Z)) + rho * Y
        return Q_value

    def tau_related_parameter(self, reports, lipschitz_constant, rho, delta, time_com):
        beat = 0.5
        alpha = 0.01
        A = 1 + 3*beat + alpha*lipschitz_constant
        B = np.sqrt(math.pow(1+beat+alpha*lipschitz_constant, 2)+4*beat)
        C = 2*beat + alpha*lipschitz_constant
        D = 1 + beat + alpha*lipschitz_constant
        eta = alpha / (1 - beat)
        phi = eta*(1 - eta*lipschitz_constant/2)
        mu = 0.1 #这个数字是可以调节，用来测试性能
        T_budget = self.Time_resource
        X = 5
        T_k_com_values = max(time_com)
        ratios = [report.dataset_ratio for report in reports]
        return np.array(ratios), A, B, C, D, alpha, np.array(delta), X, eta, phi, mu, T_budget, rho, T_k_com_values

    def compute_update(self, sample_clients):
        import fl_model

        reports = self.reporting(sample_clients)

        # 计算每次聚合后消耗的时间和能量
        time_consumption = max([report.time_consumption for report in reports])
        energy_consumption = sum([report.energy_consumption for report in reports])
        #计算lipschitz_constant,rho,以及delta,其中delta是个list
        lipschitz_constant, rho, delta = self.compute_lipschitz_rho_delta(reports)
        self.record_each_round_time_consumption.append(time_consumption)
        # Initial guess for tau_n values
        tau_initial = np.random.rand(len(sample_clients))
        para = self.tau_related_parameter(reports, lipschitz_constant, rho, delta, self.record_each_round_time_consumption)

        # 使用共轭梯度法进行优化,求出给自的$\tau^n$
        result = minimize(self.objective_function, tau_initial, args=(para), method='L-BFGS-B')
        # Extract the optimal tau_n values
        optimal_tau_n_values = result.x

        # Normalize the optimal tau_n values by dividing with the maximum value
        max_tau_n_value = np.max(optimal_tau_n_values)
        normalized_tau_n_values = optimal_tau_n_values / max_tau_n_value
        # 更新采样客户端的tau
        for i in range(len(sample_clients)):
            client_id = sample_clients[i].client_id
            self.tau[client_id] = normalized_tau_n_values.tolist()[i]

        # Print the normalized results
        print("Normalized optimal tau_n values:", normalized_tau_n_values)
        print("Minimum q_value:", result.fun)

        ##计算剩下的资源
        self.Remain_time_resource = self.Remain_time_resource - time_consumption
        self.Remain_energy_resource = self.Remain_energy_resource - energy_consumption

        # 提取最后一次的本地迭代次数的参数weights以及pbest的参数pbest_weights
        weights = [report.weights for report in reports]
        pbest_weights = [report.pbest_weights for report in reports]

        # 对各个客户端本地迭代最后一次的模型参数进行加权聚合
        aggregation_result = self.aggregation_last_local_iteration(weights, reports)
        # 比较各个pbest得到gbest
        gbest_model = self.get_gbest_model(pbest_weights)
        # 将gbest与各个客户端聚合的本地模型进行加权相加
        global_model = self.combine(aggregation_result, gbest_model)

        # 将全局模型global_model和gbest_model进行更新
        fl_model.load_weights(self.model, global_model)
        fl_model.load_weights(self.gbest_model, gbest_model)

        # Extract flattened weights (if applicable)
        if self.config.paths.reports:
            self.save_reports(round, reports)

        # Save updated global model and gbest model
        self.save_model(self.model, self.config.paths.model)
        self.save_model(self.gbest_model, self.config.paths.model)

        # Test global model accuracy
        if self.config.clients.do_test:  # Get average accuracy from client reports
            #这是加权平均的损失值，暂时用不到这个值
        #     accuracy_global_model = self.accuracy_averaging(reports)
        # else:  # Test updated model on server
            #这是全局模型带入得到的精度值
            testset = self.loader.get_testset()
            batch_size = self.config.fl.batch_size
            testloader = fl_model.get_testloader(testset, batch_size)
            accuracy_global_model = fl_model.test(self.model, testloader)

            # Extract flattened weights (if applicable)
            if self.config.paths.reports:
                self.save_reports(round, reports)

            # Save updated global model
            self.save_model(self.model, self.config.paths.model)
            self.save_model(self.gbest_model, self.config.paths.model)

        # 更新采样本的无线参数，模拟时变的无线环境
        for i in range(len(sample_clients)):
            client_id = sample_clients[i].client_id
            sample_clients[i].set_wireless_tau_parameters(self.wireless_para, self.Dis[client_id],
                                                          self.bondwidth[client_id], self.tau[client_id])

        # 打印出精度和资源消耗
        logging.info('Average accuracy: {:.2f}%\n'.format(100 * accuracy_global_model))
        logging.info('Consumed_time_resource: {:.2f}\n'.format(time_consumption))
        logging.info('Consumed_energy_resource: {:.2f}\n'.format(energy_consumption))
        logging.info('Remain_time_resource: {:.2f}\n'.format(self.Remain_time_resource))
        logging.info('Remain_energy_resource: {:.2f}\n'.format(self.Remain_energy_resource))

        return result.fun, accuracy_global_model, time_consumption, energy_consumption


    # Server operations
    @staticmethod
    def flatten_weights(weights):
        # Flatten weights into vectors
        weight_vecs = []
        for _, weight in weights:
            weight_vecs.extend(weight.flatten().tolist())

        return np.array(weight_vecs)

    def set_client_data(self, client):
        loader = self.config.loader
        # Get data partition size
        if loader != 'shard':
            if self.config.data.partition.get('size'):
                partition_size = self.config.data.partition.get('size')
            elif self.config.data.partition.get('range'):
                start, stop = self.config.data.partition.get('range')
                partition_size = random.randint(start, stop)

        # Extract data partition for client
        if loader == 'basic':
            data = self.loader.get_partition(partition_size)
        elif loader == 'bias':
            data = self.loader.get_partition(partition_size, client.pref)
        elif loader == 'shard':
            data = self.loader.get_partition()
        else:
            logging.critical('Unknown data loader type')
        self.Temp.append(data)
        # # Send data to client
        # client.set_data(data, self.config, self.Temp)

    def save_model(self, model, path):
        path += '/global'
        torch.save(model.state_dict(), path)
        logging.info('Saved global model: {}'.format(path))

    def save_reports(self, round, reports):
        import fl_model  # pylint: disable=import-error
        if reports:
            self.saved_reports['round{}'.format(round)] = [(report.client_id, self.flatten_weights(
                report.weights)) for report in reports]

        # Extract global weights
        self.saved_reports['w{}'.format(round)] = self.flatten_weights(
            fl_model.extract_weights(self.model))


