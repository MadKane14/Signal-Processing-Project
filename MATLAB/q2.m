
clear; close all; clc;


audio_file = 'File4.wav';  

drum_beat_analysis(audio_file);

function drum_beat_analysis(audio_file)
    
    [y, fs] = audioread(audio_file);
    if size(y, 2) > 1, y = mean(y, 2); end
    y = y / max(abs(y));
    duration = length(y) / fs;
    
  
    fprintf('         DRUM BEAT ANALYSIS RESULTS\n');
    fprintf('Audio File: %s\n', audio_file);
    fprintf('Sample Rate: %d Hz | Duration: %.2f sec\n', fs, duration);

    
    % Detect onsets
    fprintf('DETECTING DRUM HITS...\n');
    [onset_times, onset_samples, onset_strengths] = detect_onsets(y, fs);
    fprintf('  Hits detected: %d (%.2f hits/sec)\n\n', length(onset_times), length(onset_times)/duration);
    
    % Measure durations
    fprintf('MEASURING DURATIONS...\n');
    durations = measure_durations(y, fs, onset_samples);
    fprintf('  Avg: %.1f ms | Min: %.1f ms | Max: %.1f ms\n\n', ...
            mean(durations)*1000, min(durations)*1000, max(durations)*1000);
    
    % Extract features and cluster
    fprintf('CLUSTERING INSTRUMENTS...\n');
    features = extract_features(y, fs, onset_samples, durations);
    [labels, num_instruments] = cluster_instruments(features);
    
    for i = 1:num_instruments
        count = sum(labels == i);
        fprintf('  Instrument %d: %d hits (%.1f%%)\n', i, count, 100*count/length(labels));
    end
 
    display_results(onset_times, durations, labels, num_instruments, onset_strengths);
    
 
    plot_results(y, fs, onset_times, durations, labels, num_instruments);
  
    fprintf('         ANALYSIS COMPLETE\n');

end

function [onset_times, onset_samples, onset_strengths] = detect_onsets(y, fs)
    frame_len = round(0.02 * fs);
    hop_len = round(0.01 * fs);
    

    energy = compute_energy(y, frame_len, hop_len);
    flux = compute_flux(y, frame_len, hop_len);
    

    onset_fn = 0.6 * normalize(energy) + 0.4 * normalize(flux);
    
    win_size = round(0.5 * fs / hop_len);
    if mod(win_size, 2) == 0, win_size = win_size + 1; end
    baseline = medfilt1(onset_fn, win_size);
    local_std = movstd(onset_fn, win_size);
    threshold = median(baseline + 2.5 * local_std);
    
    % Peak detection
    min_dist = round(0.05 * fs / hop_len);
    [peaks, locs] = findpeaks(onset_fn, 'MinPeakHeight', threshold, 'MinPeakDistance', min_dist);
    
    onset_samples = round(locs * hop_len);
    onset_samples(onset_samples > length(y)) = length(y);
    onset_times = onset_samples / fs;
    onset_strengths = peaks;
end

function energy = compute_energy(y, frame_len, hop_len)
    num_frames = floor((length(y) - frame_len) / hop_len) + 1;
    energy = zeros(num_frames, 1);
    for i = 1:num_frames
        idx = (i-1) * hop_len + 1;
        frame = y(idx:min(idx + frame_len - 1, length(y)));
        energy(i) = sum(frame.^2);
    end
end

function flux = compute_flux(y, frame_len, hop_len)
    num_frames = floor((length(y) - frame_len) / hop_len) + 1;
    flux = zeros(num_frames, 1);
    nfft = 2^nextpow2(frame_len);
    prev_spec = [];
    
    for i = 1:num_frames
        idx = (i-1) * hop_len + 1;
        frame = y(idx:min(idx + frame_len - 1, length(y))) .* hamming(min(frame_len, length(y)-idx+1));
        spec = abs(fft(frame, nfft));
        spec = spec(1:nfft/2+1);
        
        if ~isempty(prev_spec)
            flux(i) = sum(max(spec - prev_spec, 0));
        end
        prev_spec = spec;
    end
    flux = movmean(flux, 3);
end

function durations = measure_durations(y, fs, onset_samples)
    num_hits = length(onset_samples);
    durations = zeros(num_hits, 1);
    
    for i = 1:num_hits
        start = onset_samples(i);
        if i < num_hits
            stop = onset_samples(i+1) - 1;
        else
            stop = length(y);
        end
        
        segment = y(start:stop);
        envelope = abs(hilbert(segment));
        threshold = 0.05 * max(envelope);
        
        decay_point = find(envelope < threshold, 1);
        if isempty(decay_point)
            durations(i) = length(segment) / fs;
        else
            durations(i) = decay_point / fs;
        end
    end
end

function features = extract_features(y, fs, onset_samples, durations)
    num_hits = length(onset_samples);
    features = zeros(num_hits, 7);  
    
    for i = 1:num_hits
        start = onset_samples(i);
        seg_len = round(min(durations(i), 0.2) * fs);
        segment = y(start:min(start + seg_len - 1, length(y)));
        
        % FFT analysis
        windowed = segment .* hamming(length(segment));
        nfft = 2^nextpow2(length(segment));
        spec = abs(fft(windowed, nfft));
        spec = spec(1:nfft/2+1);
        freqs = (0:nfft/2) * fs / nfft;
        spec = spec / sum(spec);
        
        % Extract key features
        features(i, 1) = sum(freqs' .* spec);  % Spectral centroid
        features(i, 2) = sqrt(sum((freqs' - features(i,1)).^2 .* spec));  % Spread
        features(i, 3) = freqs(find(cumsum(spec) >= 0.85*sum(spec), 1));  % Rolloff
        features(i, 4) = sqrt(mean(segment.^2));  % RMS energy
        features(i, 5) = durations(i);  % Duration
        features(i, 6) = sum(spec(freqs <= 200));  % Low freq energy
        features(i, 7) = sum(spec(freqs > 2000));  % High freq energy
    end
    
    if num_hits > 1
        features = zscore(features);
    end
end

function [labels, num_clusters] = cluster_instruments(features)
    num_hits = size(features, 1);
    
    if num_hits < 3
        labels = ones(num_hits, 1);
        num_clusters = 1;
        return;
    end
    
    num_clusters = min(3, max(2, floor(num_hits / 5)));
    
    try
        labels = kmeans(features, num_clusters, 'Replicates', 3);
    catch
    
        median_dur = median(features(:, 5));
        labels = (features(:, 5) > median_dur) + 1;
        num_clusters = 2;
    end
end

function display_results(onset_times, durations, labels, num_instruments, strengths)

    fprintf('         ALL DETECTED HITS\n');

    fprintf('Hit#  Time(s)  Duration(ms)  Instrument  Strength\n');
 

    for i = 1:length(onset_times)
        fprintf('%3d   %6.3f   %8.2f      %5d      %7.3f\n', ...
                i, onset_times(i), durations(i)*1000, labels(i), strengths(i));
    end
    

    fprintf('Total hits: %d\n', length(onset_times));
    

    fprintf('         INSTRUMENT STATISTICS\n');

    
    for inst = 1:num_instruments
        mask = labels == inst;
        fprintf('\nInstrument %d: %d hits\n', inst, sum(mask));
        fprintf('  Duration: %.1f ms (avg) | %.1f - %.1f ms (range)\n', ...
                mean(durations(mask))*1000, min(durations(mask))*1000, max(durations(mask))*1000);
        fprintf('  Time range: %.3f - %.3f sec\n', min(onset_times(mask)), max(onset_times(mask)));
        fprintf('  Hit times: ');
        hit_times = onset_times(mask);
        for j = 1:min(10, length(hit_times))
            fprintf('%.3f ', hit_times(j));
        end
        if length(hit_times) > 10
            fprintf('... (%d more)', length(hit_times) - 10);
        end
        fprintf('\n');
    end
end

function normalized = normalize(signal)
    normalized = signal - min(signal);
    if max(normalized) > 0
        normalized = normalized / max(normalized);
    end
end

function plot_results(y, fs, onset_times, durations, labels, num_instruments)
    t = (0:length(y)-1) / fs;
    colors = lines(num_instruments);
    
    figure('Position', [100, 100, 1400, 900], 'Name', 'Drum Analysis Results');

    subplot(3, 1, 1);
    plot(t, y, 'Color', [0.5 0.5 0.5], 'LineWidth', 0.5);
    hold on;

    for i = 1:length(onset_times)
        inst = labels(i);
        color = colors(inst, :);
        xline(onset_times(i), 'Color', color, 'LineWidth', 2);
        
 %duration
        end_time = onset_times(i) + durations(i);
        y_lim = ylim;
        patch([onset_times(i), end_time, end_time, onset_times(i)], ...
              [y_lim(1), y_lim(1), y_lim(2), y_lim(2)], ...
              color, 'FaceAlpha', 0.15, 'EdgeColor', 'none');
    end
    
    xlabel('Time (s)', 'FontSize', 11);
    ylabel('Amplitude', 'FontSize', 11);
    title('Audio Waveform with Detected Drum Hits', 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
    xlim([0 max(t)]);

    legend_labels = arrayfun(@(x) sprintf('Instrument %d', x), 1:num_instruments, 'UniformOutput', false);
    legend(legend_labels, 'Location', 'best');
    
    subplot(3, 1, 2);
    
    window_len = round(0.04 * fs);
    overlap = round(0.03 * fs);
    nfft = 2^nextpow2(window_len * 4);
    
    [S, F, T_spec] = spectrogram(y, hamming(window_len), overlap, nfft, fs, 'yaxis');
    
    imagesc(T_spec, F, 10*log10(abs(S)));
    set(gca, 'YDir', 'normal');
    axis xy;
    colormap(jet);
    colorbar;
    caxis([-80 0]);
    
    hold on;
    
    
    for i = 1:length(onset_times)
        inst = labels(i);
        color = colors(inst, :);
        plot([onset_times(i), onset_times(i)], [0, min(8000, fs/2)], ...
             'Color', color, 'LineWidth', 2.5, 'LineStyle', '-');
    end
    
    xlabel('Time (s)', 'FontSize', 11);
    ylabel('Frequency (Hz)', 'FontSize', 11);
    title('Spectrogram with Detected Onsets', 'FontSize', 12, 'FontWeight', 'bold');
    ylim([0 min(8000, fs/2)]);
    xlim([0 max(t)]);
    grid on;

    subplot(3, 1, 3);
    
    for i = 1:length(onset_times)
        inst = labels(i);
        color = colors(inst, :);
    
        rectangle('Position', [onset_times(i), inst-0.4, durations(i), 0.8], ...
                 'FaceColor', color, 'EdgeColor', color, 'LineWidth', 1.5);
        hold on;
    
        plot(onset_times(i), inst, 'o', 'MarkerSize', 8, ...
             'MarkerFaceColor', color, 'MarkerEdgeColor', 'k', 'LineWidth', 1);
    end
    
    xlabel('Time (s)', 'FontSize', 11);
    ylabel('Instrument ID', 'FontSize', 11);
    title('Instrument Activity Timeline', 'FontSize', 12, 'FontWeight', 'bold');
    
    if num_instruments > 0
        yticks(1:num_instruments);
        ylim([0.5 num_instruments+0.5]);
    else
        ylim([0 1]);
    end
    
    xlim([0 max(t)]);
    grid on;
    
    sgtitle('Drum Beat Analysis - Visual Results', 'FontSize', 14, 'FontWeight', 'bold');
    
    fprintf('\nVisualizations generated successfully!\n');
end