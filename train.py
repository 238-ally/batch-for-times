import torch
import torch.nn.functional as F 
from torchvision import datasets,transforms
from torch.utils.data import DataLoader
from model import Net

def main():
    train_data=datasets.MNIST(
        root='train',
        train=True,
        download=True,
        transform=transforms.ToTensor()
    )
    loader=DataLoader(train_data,batch_size=64,shuffle=True)

    model=Net()
    optimizer=torch.optim.SGD(model.parameters(),lr=0.01)
    model.train()

    for epoch in range(3):
        for images,labels in loader:
            output=model(images)
            loss=F.cross_entropy(output,labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"第{epoch+1}轮完成")

    torch.save(model.state_dict(),"model.pth")
    print("已保存")

if __name__=="__main__":
    main()