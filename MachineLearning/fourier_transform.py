import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
# sns.set()
f = 3.0
t = np.arange(0,2,0.001) 

# wave = np.cos(2*np.pi*f*t)
wave = 2*np.cos(2*np.pi*f*t) + 5*np.cos(2*np.pi*f*2*t)

plt.rcParams["figure.figsize"] = (10,5)
plt.plot(t,wave)
plt.title("Cosine Wave with 3 Hz frequency")
plt.ylabel("Amplitude")
plt.xlabel('Time (in seconds)')

r_cord = []
min_freq_range = 0.0
max_freq_range = 10.0
sf_list = np.arange(min_freq_range, max_freq_range, 0.1)
for sf in sf_list:
    r_cord.append( [(wave[i], t[i]*sf*2*np.pi) for i in range(len(t)) ] )
x_cord , y_cord = [], []
for l in range(len(r_cord)):
    x_cord.append( [amp*np.cos(theta) for (amp,theta) in r_cord[l]] )
    y_cord.append( [amp*np.sin(theta) for (amp,theta) in r_cord[l]] )
# plt.show()

mean_list = []
plots_per_page = 9
rows, cols = 3, 3

for l in range(len(r_cord)):
    # Start a new figure every 4 plots
    if l % plots_per_page == 0:
        plt.figure(figsize=(7, 7))

    plt.subplot(rows, cols, (l % plots_per_page) + 1)
    plt.plot(x_cord[l], y_cord[l])
    plt.plot(np.mean(x_cord[l]), np.mean(y_cord[l]), 'or')
    plt.title("Sampling Freq = " + str(round(sf_list[l], 2)) + " Hz")

    # Store COM
    x_mean = np.sum(x_cord[l])
    mean_list.append(x_mean)

    # Show figure after 4 plots or at the last plot
    if (l % plots_per_page == plots_per_page - 1) or (l == len(r_cord) - 1):
        plt.tight_layout()
# plt.show()

# plt.rcParams["figure.figsize"] = (10,5)
plt.figure(figsize=(10, 5))
plt.xlabel("Frequeny (in Hz)")
plt.xticks(np.arange(min(sf_list), max(sf_list), 0.5))
# sns.set()
plt.plot(sf_list,mean_list)
plt.show()