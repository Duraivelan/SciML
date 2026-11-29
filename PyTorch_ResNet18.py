# setup cell — run once
model = resnet18(weights=ResNet18_Weights.DEFAULT)
optim = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
data, labels = torch.rand(1, 3, 64, 64), torch.rand(1, 1000)

# training cell — run as often as you like
for i in range(20):
    optim.zero_grad()
    loss = ((model(data) - labels) ** 2).mean()
    loss.backward()
    optim.step()
    print(i, loss.item())
