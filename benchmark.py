import time 
import statistics  
import concurrent.futures  #并发库,提供线程池ThreadPoolExecutor
import requests #HTTP客户端,发POST请求

URL="http://127.0.0.1:8000/predict"     #服务地址
N=200                  #总请求数
WORKERS=16             #并发线程数

PAYLOAD={"pixels":[0.0]*784}

#r=....这行表iOS发一个HTTP POST 请求发到本机的predict接口(URL),并且把PAYLOAD这个dict转成json格式
#r.json()["prediction"]表示把JSON文本解析会python dict
def one_request(_):
    t0=time.perf_counter()
    r=requests.post(URL,json=PAYLOAD)     #json=自动把dict序列转为JSON
    lat=time.perf_counter()-t0
    return lat,r.json()["prediction"]

#预热10次,让模型和线程池进入稳定状态,排除首次初始化开销
for _ in range(10):
    one_request(0)

#并发发N个请求
t0=time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
      results=list(pool.map(one_request,range(N)))    #map收集所有返回值,顺序对应
elapsed=time.perf_counter()-t0

latencies=sorted(r[0] for r in results)      #取所有延迟并且排序
qps=N/elapsed 
print(f"batch并发压测:总请求={N},并发={WORKERS},总耗时={elapsed:.2f}秒")
print(f"QPS={qps:.1f}请求/秒")
print(f"平均延迟={statistics.mean(latencies)*1000:.1f}毫秒")
print(f"p50={latencies[int(N*0.50)]*1000:.1f}毫秒")
print(f"p95={latencies[int(N*0.95)]*1000:.1F}毫秒")
print(f"p99={latencies[int(N*0.99)]*1000:.1f}毫秒")