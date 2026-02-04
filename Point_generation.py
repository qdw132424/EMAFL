import random
import math
import numpy as np
import matplotlib.pyplot as plt

def getRandomPointInCircle(num, radius, centerx, centery):
    samplePoint = []
    for i in range(num):
        theta = random.random() * 2 * np.pi
        r = random.uniform(0, radius ** 2)
        x = math.cos(theta) * (r ** 0.5) + centerx
        y = math.sin(theta) * (r ** 0.5) + centery
        samplePoint.append(((x), (y)))
        plt.plot(x, y, '*', color="blue")

    return samplePoint
def text_save(filename, data):#filename为写入CSV文件的路径，data为要写入数据列表.
    file = open(filename,'a')
    for i in range(len(data)):
        s = str(data[i]).replace('[','').replace(']','')#去除[],这两行按数据不同，可以选择
        s = s.replace("'",'').replace(',','') +'\n'   #去除单引号，逗号，每行末尾追加换行符
        file.write(s)
    file.close()
    print("保存成功")

if __name__ == "__main__":
    c = []
    d = []
    num = 100
    radius = 500
    centerx,centery = 0, 0
    samp = getRandomPointInCircle(num, radius, centerx, centery)
    for i in range(len(samp)):
        b = samp[i][1]
        a = i
        c.append(a)
        d.append(b)
    print("sample point" , samp)
    file = open("one.txt", 'w').close()
    text_save('one.txt', c)
    file = open("two.txt", 'w').close()
    text_save('two.txt', d)
    plt.legend()
    plt.show()


# import numpy as np, numpy.random
# import torch
# A = []
# a=torch.tensor(np.random.dirichlet(np.ones(100)).reshape(1, 100))
# _, indices = a.sort(descending = True)




