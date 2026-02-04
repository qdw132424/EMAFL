import torch

# Example list with tuples containing character and tensor
data_list = [('A', torch.randn(5, 5)), ('B', torch.randn(5, 5)),
             ('C', torch.randn(5, 5)), ('D', torch.randn(5, 5)),
             ('E', torch.randn(5, 5)), ('F', torch.randn(5, 5)),
             ('G', torch.randn(5, 5)), ('H', torch.randn(5, 5))]

# Scale the tensors within [-0.001, 0.001] range
scaling_factor = 0.001
for char, tensor in data_list:
    tensor.mul_(scaling_factor)  # Scale the tensor in-place
    tensor.clamp_(-0.001, 0.001)  # Clamp the tensor values to the desired range

# Print the scaled and clamped tensors
for char, tensor in data_list:
    print(f"Character {char}:\n{tensor}\n")
