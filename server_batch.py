import threading  #导入线程库
import queue 
import time 
import torch    #导入PyTorch,张量计算模型推理
from fastapi import FastAPI #搭建HTTP服务框架
from pydantic import BaseModel  #自动校验请求数据格式
from model import Net

#torch.load读权重,weights_only=True表示只读取权重不执行代码
#eval表示切换到推理模式
model=Net()
model.load_state_dict(torch.load("model.pth",weights_only=True))
model.eval()

BATCH_SIZE=16
BATCH_WAIT=0.01

#threading.Event()是线程之间的信号灯,内部是一个布尔标识位,是False时就阻塞等待,变成True时幻想所有在wait中的线程
class Task:
    def __init__(self,pixels):
        self.pixels=pixels
        self.event=threading.Event()
        self.result=None

req_queue=queue.Queue()

def batch_worker():
    while True:
        first=req_queue.get() #取第一个请求
        batch=[first]    #先放进批次
        deadline=time.perf_counter()+BATCH_WAIT

   #try.......except是捕获异常 
        while len(batch)<BATCH_SIZE:   #没攒够批次就继续攒
            remain=deadline-time.perf_counter()
            if remain<=0:
                break
            try:
                batch.append(req_queue.get(timeout=remain)) #再抓一个最多等remain秒
            except queue.Empty:
                break

        xs=torch.tensor([t.pixels for t in batch],dtype=torch.float32).view(-1,1,28,28)
        with torch.no_grad():
            outputs=model(xs)
            #.tolist()把张量转成python列表
            preds=outputs.argmax(dim=1).tolist()  #从模型输出里取出每个样本的预测类别`,转成`python列表

        #event.set()是唤醒机制
        for t,p in zip(batch,preds):   #zip配对,第i个任务匹配第i个预测
            t.result=p
            t.event.set()   #event.set():按响闹钟,唤醒等待的请求线程

#.Thread()表示创建一线程,daemon=True表示主程序退出时它自动跟着结束,不会拖着进程不让退
#.start表示真正启动进程,启动后batch_worker里面的while true就一直转
threading.Thread(target=batch_worker,daemon=True).start()

#创建一个FastApi对象
#BaseModel可以自动校验数据
app=FastAPI()
class ImageRequest(BaseModel):
    pixels:list

# @是装饰器,给函数添标签附加功能
@app.post("/predict")
def predict(req:ImageRequest):
    task=Task(req.pixels)
    req_queue.put(task)
    task.event.wait()
    return{"prediction":task.result}