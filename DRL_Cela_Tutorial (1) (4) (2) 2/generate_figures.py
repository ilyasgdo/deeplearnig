import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.linalg import inv
from keras import models, layers, optimizers

S = np.loadtxt('Data_EEG.txt', skiprows=1, unpack=True)
n = len(S)

v = []
m = []
for i in range(30):
    v = np.concatenate((v, [1.2*np.sin(2*np.pi*(1/3)), 1.2*np.sin(2*np.pi*(2/3)), 1.2*np.sin(2*np.pi*(3/3))]))
    m = np.concatenate((m, [0.12*np.sin((2*np.pi*(1/3))+np.pi/2), 0.12*np.sin((2*np.pi*(2/3))+np.pi/2), 0.12*np.sin((2*np.pi*(3/3))+np.pi/2)]))
t = S + m

# Figure 1: Original and Noisy Signal
plt.figure(figsize=(12,5))
plt.plot(S, label='original signal')
plt.plot(t, label='noisy signal')
plt.legend(loc='upper left')
plt.title('Original and Noisy EEG Signal')
plt.xlabel('number of samples')
plt.ylabel('signal samples amplitude')
plt.tight_layout()
plt.savefig('figures/fig1_original_noisy.png', dpi=150)
plt.close()

# Optimal solution
Cov_R = np.cov(v[1:90], v[0:89])
V = np.array([v[1:90], v[0:89]])
T = t[1:90]
Cov_h = np.dot(V, T.T) / len(t[1:])
w1 = np.dot(inv(Cov_R), Cov_h.T)
a1 = np.dot(w1.T, V)
e1 = T - a1

# Figure 2: Optimal filtered
plt.figure(figsize=(12,5))
plt.plot(S[1:90], label='original signal')
plt.plot(e1, label='filtered signal')
plt.legend(loc='upper right')
plt.title('Filtered EEG Signal - Optimal Solution')
plt.xlabel('number of samples')
plt.ylabel('signal samples amplitude')
plt.tight_layout()
plt.savefig('figures/fig2_optimal.png', dpi=150)
plt.close()

# Iterative order 1
alpha = 0.01
n_epochs = 500
w_iter = np.zeros(2)
erreurs = []
for epoch in range(n_epochs):
    somme_erreur = 0
    for k in range(1, 90):
        entree = np.array([v[k], v[k-1]])
        sortie = np.dot(w_iter, entree)
        e = t[k] - sortie
        w_iter = w_iter + 2 * alpha * e * entree
        somme_erreur = somme_erreur + e**2
    erreurs.append(somme_erreur / 89)

a_iter = np.zeros(89)
for k in range(1, 90):
    a_iter[k-1] = w_iter[0]*v[k] + w_iter[1]*v[k-1]
e_iter = t[1:90] - a_iter

# Figure 3: Iterative filtered order 1
plt.figure(figsize=(12,5))
plt.plot(S[1:90], label='original signal')
plt.plot(e_iter, label='filtered signal')
plt.legend(loc='upper right')
plt.title('Filtered EEG Signal - Iterative LMS Order 1')
plt.xlabel('number of samples')
plt.ylabel('signal samples amplitude')
plt.tight_layout()
plt.savefig('figures/fig3_iterative1.png', dpi=150)
plt.close()

# Figure 4: Learning curve order 1
plt.figure(figsize=(8,4))
plt.plot(erreurs)
plt.title('Learning Curve - LMS Order 1')
plt.xlabel('epoch')
plt.ylabel('mean squared error')
plt.tight_layout()
plt.savefig('figures/fig4_learning1.png', dpi=150)
plt.close()

# Iterative order 2
alpha2 = 0.01
n_epochs2 = 500
w_iter2 = np.zeros(3)
for epoch in range(n_epochs2):
    for k in range(2, 90):
        entree = np.array([v[k], v[k-1], v[k-2]])
        sortie = np.dot(w_iter2, entree)
        e = t[k] - sortie
        w_iter2 = w_iter2 + 2 * alpha2 * e * entree

a_iter2 = np.zeros(88)
for k in range(2, 90):
    a_iter2[k-2] = w_iter2[0]*v[k] + w_iter2[1]*v[k-1] + w_iter2[2]*v[k-2]
e_iter2 = t[2:90] - a_iter2

# Figure 5: Iterative filtered order 2
plt.figure(figsize=(12,5))
plt.plot(S[2:90], label='original signal')
plt.plot(e_iter2, label='filtered signal')
plt.legend(loc='upper right')
plt.title('Filtered EEG Signal - Iterative LMS Order 2')
plt.xlabel('number of samples')
plt.ylabel('signal samples amplitude')
plt.tight_layout()
plt.savefig('figures/fig5_iterative2.png', dpi=150)
plt.close()

# KERAS order 1
X_keras = np.zeros((89, 2))
for k in range(1, 90):
    X_keras[k-1, 0] = v[k]
    X_keras[k-1, 1] = v[k-1]
Y_keras = t[1:90]
modele = models.Sequential()
modele.add(layers.Dense(1, activation='linear', input_shape=(2,), use_bias=False))
optimiseur = optimizers.SGD(learning_rate=0.01)
modele.compile(optimizer=optimiseur, loss='mse')
historique = modele.fit(X_keras, Y_keras, epochs=500, verbose=0)
poids_keras = modele.get_weights()[0].flatten()
a_keras = modele.predict(X_keras, verbose=0).flatten()
e_keras = Y_keras - a_keras

# Figure 6: KERAS filtered order 1
plt.figure(figsize=(12,5))
plt.plot(S[1:90], label='original signal')
plt.plot(e_keras, label='filtered signal')
plt.legend(loc='upper right')
plt.title('Filtered EEG Signal - KERAS Order 1')
plt.xlabel('number of samples')
plt.ylabel('signal samples amplitude')
plt.tight_layout()
plt.savefig('figures/fig6_keras1.png', dpi=150)
plt.close()

# Figure 7: KERAS learning curve order 1
plt.figure(figsize=(8,4))
plt.plot(historique.history['loss'])
plt.title('KERAS Training Loss - Order 1')
plt.xlabel('epoch')
plt.ylabel('MSE loss')
plt.tight_layout()
plt.savefig('figures/fig7_keras_loss1.png', dpi=150)
plt.close()

# KERAS order 2
X_keras2 = np.zeros((88, 3))
for k in range(2, 90):
    X_keras2[k-2, 0] = v[k]
    X_keras2[k-2, 1] = v[k-1]
    X_keras2[k-2, 2] = v[k-2]
Y_keras2 = t[2:90]
modele2 = models.Sequential()
modele2.add(layers.Dense(1, activation='linear', input_shape=(3,), use_bias=False))
optimiseur2 = optimizers.SGD(learning_rate=0.01)
modele2.compile(optimizer=optimiseur2, loss='mse')
historique2 = modele2.fit(X_keras2, Y_keras2, epochs=500, verbose=0)
poids_keras2 = modele2.get_weights()[0].flatten()
a_keras2 = modele2.predict(X_keras2, verbose=0).flatten()
e_keras2 = Y_keras2 - a_keras2

# Figure 8: KERAS filtered order 2
plt.figure(figsize=(12,5))
plt.plot(S[2:90], label='original signal')
plt.plot(e_keras2, label='filtered signal')
plt.legend(loc='upper right')
plt.title('Filtered EEG Signal - KERAS Order 2')
plt.xlabel('number of samples')
plt.ylabel('signal samples amplitude')
plt.tight_layout()
plt.savefig('figures/fig8_keras2.png', dpi=150)
plt.close()

# Figure 9: KERAS learning curve order 2
plt.figure(figsize=(8,4))
plt.plot(historique2.history['loss'])
plt.title('KERAS Training Loss - Order 2')
plt.xlabel('epoch')
plt.ylabel('MSE loss')
plt.tight_layout()
plt.savefig('figures/fig9_keras_loss2.png', dpi=150)
plt.close()

# Manual simulation order 1
a_manuel = np.zeros(89)
for k in range(1, 90):
    a_manuel[k-1] = poids_keras[0]*v[k] + poids_keras[1]*v[k-1]
e_manuel = t[1:90] - a_manuel

plt.figure(figsize=(12,5))
plt.plot(S[1:90], label='original signal')
plt.plot(e_manuel, label='filtered signal')
plt.legend(loc='upper right')
plt.title('Manual Simulation with KERAS Weights - Order 1')
plt.xlabel('number of samples')
plt.ylabel('signal samples amplitude')
plt.tight_layout()
plt.savefig('figures/fig10_manual1.png', dpi=150)
plt.close()

# Manual simulation order 2
a_manuel2 = np.zeros(88)
for k in range(2, 90):
    a_manuel2[k-2] = poids_keras2[0]*v[k] + poids_keras2[1]*v[k-1] + poids_keras2[2]*v[k-2]
e_manuel2 = t[2:90] - a_manuel2

plt.figure(figsize=(12,5))
plt.plot(S[2:90], label='original signal')
plt.plot(e_manuel2, label='filtered signal')
plt.legend(loc='upper right')
plt.title('Manual Simulation with KERAS Weights - Order 2')
plt.xlabel('number of samples')
plt.ylabel('signal samples amplitude')
plt.tight_layout()
plt.savefig('figures/fig11_manual2.png', dpi=150)
plt.close()

# Predict order 1
a_predict = modele.predict(X_keras, verbose=0).flatten()
e_predict = Y_keras - a_predict

plt.figure(figsize=(12,5))
plt.plot(S[1:90], label='original signal')
plt.plot(e_predict, label='filtered signal')
plt.legend(loc='upper right')
plt.title('Simulation with model.predict - Order 1')
plt.xlabel('number of samples')
plt.ylabel('signal samples amplitude')
plt.tight_layout()
plt.savefig('figures/fig12_predict1.png', dpi=150)
plt.close()

# Predict order 2
a_predict2 = modele2.predict(X_keras2, verbose=0).flatten()
e_predict2 = Y_keras2 - a_predict2

plt.figure(figsize=(12,5))
plt.plot(S[2:90], label='original signal')
plt.plot(e_predict2, label='filtered signal')
plt.legend(loc='upper right')
plt.title('Simulation with model.predict - Order 2')
plt.xlabel('number of samples')
plt.ylabel('signal samples amplitude')
plt.tight_layout()
plt.savefig('figures/fig13_predict2.png', dpi=150)
plt.close()

# Print comparison
mse_opt = np.mean((S[1:90] - e1)**2)
mse_iter = np.mean((S[1:90] - e_iter)**2)
mse_keras = np.mean((S[1:90] - e_keras)**2)
mse_iter2 = np.mean((S[2:90] - e_iter2)**2)
mse_keras2 = np.mean((S[2:90] - e_keras2)**2)

print('--- Results ---')
print('Optimal weights 1:', w1)
print('Iterative weights 1:', w_iter)
print('KERAS weights 1:', poids_keras)
print('Iterative weights 2:', w_iter2)
print('KERAS weights 2:', poids_keras2)
print('MSE optimal 1:', mse_opt)
print('MSE iterative 1:', mse_iter)
print('MSE KERAS 1:', mse_keras)
print('MSE iterative 2:', mse_iter2)
print('MSE KERAS 2:', mse_keras2)
print('All figures saved!')