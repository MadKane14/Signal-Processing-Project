clear; close all; clc;

fs = 1000;              % Sampling frequency
Ts = 1/fs;              % Sampling interval
t_end = 0.2;            % Duration 
t = 0:Ts:t_end;         % Ideal time vector
N = length(t);          
Delta = Ts/10;          % Jitter step size unit

% Signal Definitions
sig1 = @(t) sin(2*pi*50*t); 
sig2 = @(t) sinc(100*(t - 0.1)); 
sig3 = @(t) sin(2*pi*50*t + 2*pi*100*t.^2); 

signal_funcs = {sig1, sig2, sig3};
signal_names = {'Single Sinusoid (50 Hz)', 'Bandlimited Sinc Pulse', 'Linear Chirp'};

K_values = 1:4;         % Jitter range parameters
num_trials = 20;       

% Storage for metrics
mse_jitter = zeros(3, length(K_values));
snr_jitter = zeros(3, length(K_values));

fprintf('--- Scenario A: Timing Jitter ---\n');

for sig_idx = 1:3
    % Get function handle and generate ideal signal
    curr_sig_func = signal_funcs{sig_idx};
    x_ideal = curr_sig_func(t); 
    
    fprintf('Processing: %s\n', signal_names{sig_idx});
    
    for k_idx = 1:length(K_values)
        K = K_values(k_idx);
        mse_trials = zeros(1, num_trials);
        snr_trials = zeros(1, num_trials);
        
        for trial = 1:num_trials
            % Generate jittered samples
            [x_hat, t_jittered] = generate_jittered_samples(curr_sig_func, t, K, Delta);
            
            % Reconstruct to ideal grid
            x_reconstructed = reconstruct_jittered_lagrange(x_hat, t_jittered, t, Ts);
            
            % Calc Metrics
            mse_trials(trial) = mean((x_ideal - x_reconstructed).^2);
            noise_var = var(x_ideal - x_reconstructed);
            if noise_var < 1e-10; noise_var = 1e-10; end 
            snr_trials(trial) = 10*log10(var(x_ideal)/noise_var);
        end
        
        mse_jitter(sig_idx, k_idx) = mean(mse_trials);
        snr_jitter(sig_idx, k_idx) = mean(snr_trials);
        
        fprintf('  K=%d: MSE=%.6f, SNR=%.2f dB\n', K, mse_jitter(sig_idx, k_idx), snr_jitter(sig_idx, k_idx));
    end
    fprintf('\n');
end

figure('Color', 'k', 'Name', 'Scenario A: Jitter Analysis'); % Dark figure background
K_demo = 3;

for sig_idx = 1:3
    curr_sig_func = signal_funcs{sig_idx};
    x_ideal = curr_sig_func(t);
    
    [x_hat, t_jittered] = generate_jittered_samples(curr_sig_func, t, K_demo, Delta);
    x_reconstructed = reconstruct_jittered_lagrange(x_hat, t_jittered, t, Ts);
    
    % Original vs Jittered
    subplot(3, 2, (sig_idx-1)*2 + 1);
    plot(t, x_ideal, 'c-', 'LineWidth', 1.5); hold on; % Cyan for ideal
    stem(t_jittered, x_hat, 'm', 'Marker', '.', 'MarkerSize', 8); % Magenta for samples
    set(gca, 'Color', [0.1 0.1 0.1], 'XColor', 'w', 'YColor', 'w'); % Dark axes
    title(sprintf('%s (K=%d)', signal_names{sig_idx}, K_demo), 'Color', 'w');
    legend('Ideal', 'Jittered', 'Location', 'best', 'TextColor', 'w', 'Color', 'none');
    grid on;
    
    % Reconstruction vs Ideal
    subplot(3, 2, (sig_idx-1)*2 + 2);
    plot(t, x_ideal, 'c-', 'LineWidth', 1.5); hold on;
    plot(t, x_reconstructed, 'y--', 'LineWidth', 1.5); % Yellow dash for recon
    set(gca, 'Color', [0.1 0.1 0.1], 'XColor', 'w', 'YColor', 'w');
    title('Reconstruction', 'Color', 'w');
    legend('Ideal', 'Reconstructed', 'Location', 'best', 'TextColor', 'w', 'Color', 'none');
    grid on;
end

figure('Color', 'k', 'Name', 'Part A Performance: Jitter');

% 1. Plot MSE (Left)
subplot(1,2,1);
plot(K_values, mse_jitter(1,:), 'c-o', 'LineWidth', 1.5); hold on;
plot(K_values, mse_jitter(2,:), 'y-s', 'LineWidth', 1.5);
plot(K_values, mse_jitter(3,:), 'm-^', 'LineWidth', 1.5);
% Visuals
set(gca, 'Color', [0.1 0.1 0.1], 'XColor', 'w', 'YColor', 'w', 'YScale', 'log');
xlabel('K (Jitter Factor)'); 
ylabel('Mean Squared Error (Log Scale)');
title('MSE vs Jitter Severity', 'Color', 'w');
legend(signal_names, 'TextColor', 'w', 'Color', 'none', 'Location', 'best');
grid on;

% 2. Plot SNR (Right)
subplot(1,2,2);
plot(K_values, snr_jitter(1,:), 'c-o', 'LineWidth', 1.5); hold on;
plot(K_values, snr_jitter(2,:), 'y-s', 'LineWidth', 1.5);
plot(K_values, snr_jitter(3,:), 'm-^', 'LineWidth', 1.5);
% Visuals 
set(gca, 'Color', [0.1 0.1 0.1], 'XColor', 'w', 'YColor', 'w');
xlabel('K (Jitter Factor)'); 
ylabel('SNR (dB)');
title('SNR vs Jitter Severity', 'Color', 'w');
legend(signal_names, 'TextColor', 'w', 'Color', 'none', 'Location', 'best');
grid on;


function [x_hat, t_jittered] = generate_jittered_samples(sig_func, t, K, Delta)
    N = length(t);
    kn = randi([-K, K], 1, N);  % Random integer deviations
    t_jittered = t + kn * Delta; % Jittered time stamps
    x_hat = sig_func(t_jittered); % Evaluate AMPLITUDE at the jittered time
end

function x_reconstructed = reconstruct_jittered_lagrange(x_hat, t_jittered, t_ideal, Ts)
    % Local polynomial interpolation (Lagrange)
    N = length(x_hat);
    x_reconstructed = zeros(1, N);
    window_size = 5; % Number of neighbors to use for polyfit
    half_win = floor(window_size/2);
    
    for n = 1:N
        % Define local neighborhood indices
        n_start = max(1, n - half_win);
        n_end = min(N, n + half_win);
        idx_range = n_start:n_end;
        
        % Get data points in the neighborhood
        t_local = t_jittered(idx_range);
        x_local = x_hat(idx_range);
        
        % Fit polynomial to non-uniform samples
        p = polyfit(t_local, x_local, min(3, length(t_local)-1));
        
        % Evaluate at the IDEAL time instant
        x_reconstructed(n) = polyval(p, t_ideal(n));
    end
end