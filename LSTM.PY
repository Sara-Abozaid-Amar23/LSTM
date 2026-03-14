import numpy as np

# Activation functions
def sigmoid(x):
    return 1/(1+np.exp(-x))

def tanh(x):
    return np.tanh(x)

# Input sequence
X = [1,2,3]

# LSTM weights 
Wf = 0.7
Wi = 0.6
Wc = 0.5
Wo = 0.8

Uf = 0.4
Ui = 0.3
Uc = 0.2
Uo = 0.5

bf = bi = bc = bo = 0

# Initial states
h = 0
c = 0

print("Initial hidden state:",h)
print("Initial cell state:",c)
print()

# Forward pass
for t,x in enumerate(X):

    f = sigmoid(Wf*x + Uf*h + bf)
    i = sigmoid(Wi*x + Ui*h + bi)
    c_tilde = tanh(Wc*x + Uc*h + bc)

    c = f*c + i*c_tilde

    o = sigmoid(Wo*x + Uo*h + bo)

    h = o * tanh(c)

    print("Time Step",t+1)
    print("Forget gate:",round(f,4))
    print("Input gate:",round(i,4))
    print("Candidate cell:",round(c_tilde,4))
    print("Cell state:",round(c,4))
    print("Output gate:",round(o,4))
    print("Hidden state:",round(h,4))
    print()

# Output layer 
Wy = 4.41
y_pred = Wy*h

print("Final hidden state:",round(h,4))
print("Predicted next value:",round(y_pred,2))