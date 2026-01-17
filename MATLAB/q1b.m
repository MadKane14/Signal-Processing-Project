clear; close all; clc;

fs = 1000;              
Ts = 1/fs;             
t = 0:Ts:0.2;        
N = length(t);         

x1 = sin(2*pi*50*t);
x2 = sinc(100*(t - 0.1)); 
x3 = sin(2*pi*50*t + 2*pi*100*t.^2);
signals = {x1, x2, x3};
signal_names = {'Single Sinusoid (50 Hz)', 'Bandlimited Sinc Pulse', 'Linear Chirp'};

p_values = [0.01, 0.05, 0.1, 0.2]; % Probability of missing sample
num_trials = 20;

mse_missing = zeros(3, length(p_values));
snr_missing = zeros(3, length(p_values));

for sig_idx = 1:3
    x = signals{sig_idx};
    fprintf('Processing: %s\n', signal_names{sig_idx});
    
    for p_idx = 1:length(p_values)
        p = p_values(p_idx);
        mse_trials = zeros(1, num_trials);
        snr_trials = zeros(1, num_trials);
        
        for trial = 1:num_trials
            % Generate missing samples
            [x_tilde, mask] = generate_missing_samples(x, p);
            
            % Reconstruct
            x_reconstructed = reconstruct_missing_samples(x_tilde, mask, t);
           
            % Metrics
            mse_trials(trial) = mean((x - x_reconstructed).^2);
            noise_var = var(x - x_reconstructed);
            if noise_var < 1e-10; noise_var = 1e-10; end
            snr_trials(trial) = 10*log10(var(x)/noise_var);
        end
        
        mse_missing(sig_idx, p_idx) = mean(mse_trials);
        snr_missing(sig_idx, p_idx) = mean(snr_trials);
        
        fprintf('  p=%.2f: MSE=%.6f, SNR=%.2f dB\n', p, mse_missing(sig_idx, p_idx), snr_missing(sig_idx, p_idx));
    end
    fprintf('\n');
end

figure('Color', 'k', 'Name', 'Scenario B: Missing Samples Analysis');
p_demo = 0.1;

for sig_idx = 1:3
    x = signals{sig_idx};
    [x_tilde, mask] = generate_missing_samples(x, p_demo);
    x_reconstructed = reconstruct_missing_samples(x_tilde, mask, t);
    
    % Original vs Available
    subplot(3, 2, (sig_idx-1)*2 + 1);
    plot(t, x, 'c-', 'LineWidth', 1.5); hold on; % Cyan Original
    plot(t(mask), x_tilde(mask), 'g.', 'MarkerSize', 10); % Green dots present
    plot(t(~mask), x(~mask), 'rx', 'LineWidth', 1.5); % Red x missing
    set(gca, 'Color', [0.1 0.1 0.1], 'XColor', 'w', 'YColor', 'w');
    title(sprintf('%s (p=%.2f)', signal_names{sig_idx}, p_demo), 'Color', 'w');
    legend('Original', 'Available', 'Missing', 'Location', 'best', 'TextColor', 'w', 'Color', 'none');
    grid on;
    
    % Reconstruction vs Ideal
    subplot(3, 2, (sig_idx-1)*2 + 2);
    plot(t, x, 'c-', 'LineWidth', 1.5); hold on;
    plot(t, x_reconstructed, 'y--', 'LineWidth', 1.5); % Yellow reconstructed
    set(gca, 'Color', [0.1 0.1 0.1], 'XColor', 'w', 'YColor', 'w');
    title('Reconstruction', 'Color', 'w');
    legend('Ideal', 'Filled', 'Location', 'best', 'TextColor', 'w', 'Color', 'none');
    grid on;
end

figure('Color', 'k', 'Name', 'Part B Performance: Missing Samples');

% 1. Plot MSE (Left)
subplot(1,2,1);
plot(p_values, mse_missing(1,:), 'c-o', 'LineWidth', 1.5); hold on;
plot(p_values, mse_missing(2,:), 'y-s', 'LineWidth', 1.5);
plot(p_values, mse_missing(3,:), 'm-^', 'LineWidth', 1.5);
% Visuals (Dark Mode + Log Scale)
set(gca, 'Color', [0.1 0.1 0.1], 'XColor', 'w', 'YColor', 'w', 'YScale', 'log');
xlabel('Probability of Missing (p)'); 
ylabel('Mean Squared Error (Log Scale)');
title('MSE vs Missing Probability', 'Color', 'w');
legend(signal_names, 'TextColor', 'w', 'Color', 'none', 'Location', 'best');
grid on;

% 2. Plot SNR (Right)
subplot(1,2,2);
plot(p_values, snr_missing(1,:), 'c-o', 'LineWidth', 1.5); hold on;
plot(p_values, snr_missing(2,:), 'y-s', 'LineWidth', 1.5);
plot(p_values, snr_missing(3,:), 'm-^', 'LineWidth', 1.5);
% Visuals (Dark Mode)
set(gca, 'Color', [0.1 0.1 0.1], 'XColor', 'w', 'YColor', 'w');
xlabel('Probability of Missing (p)'); 
ylabel('SNR (dB)');
title('SNR vs Missing Probability', 'Color', 'w');
legend(signal_names, 'TextColor', 'w', 'Color', 'none', 'Location', 'best');
grid on;

function [x_tilde, mask] = generate_missing_samples(x, p)
    N = length(x);
    mask = rand(1, N) > p;  % 1 if present, 0 if missing
    x_tilde = x;
    x_tilde(~mask) = NaN;   % Mark missing as NaN
end

function x_reconstructed = reconstruct_missing_samples(x_tilde, mask, t)
    
    x_reconstructed = x_tilde;
    
    % Indices of data we HAVE
    idx_present = find(mask);
    t_present = t(mask);
    x_present = x_tilde(mask);
    
    % Indices of data we NEED
    idx_missing = find(~mask);
    t_missing = t(~mask);
    
    if isempty(idx_missing)
        return;
    end
    
    % Interpolate only at the missing spots
    x_filled = interp1(t_present, x_present, t_missing, 'pchip', 'extrap');
    
    x_reconstructed(idx_missing) = x_filled;
end