import torch
def grad(u, x):
return torch.autograd.grad(u.sum(), x, create_graph=True)[0]
def pinn_loss(net_a, net_b, x_a, x_b, x_if, x_bc, T_bc, k_a, k_b):
# PDE residual in each region: div(k grad T) = 0 (steady, 1-D for clarity)
x_a.requires_grad_(True); x_b.requires_grad_(True); x_if.requires_grad_(True)
r_a = grad(k_a * grad(net_a(x_a), x_a), x_a)
r_b = grad(k_b * grad(net_b(x_b), x_b), x_b)
# interface: same temperature and same heat flux on both sides
Ta, Tb = net_a(x_if), net_b(x_if)
flux_jump = k_a * grad(Ta, x_if) - k_b * grad(Tb, x_if)
# outer boundary condition
bc = net_a(x_bc) - T_bc
return (r_a.pow(2).mean() + r_b.pow(2).mean()
+ 10 * (Ta - Tb).pow(2).me

#Core snippet: training schedule
opt = torch.optim.Adam(params, lr=1e-3)
for it in range(20000): # robust early progress
opt.zero_grad(); loss = pinn_loss(...); loss.backward(); opt.step()
lbfgs = torch.optim.LBFGS(params, max_iter=5000, line_search_fn="strong_wolfe")
def closure():
lbfgs.zero_grad(); l = pinn_loss(...); l.backward(); return l
lbfgs.step(closure) # sharp final refinement
