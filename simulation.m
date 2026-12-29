% Long Fano experiment. For short examples use test.m or test_viterbi.m.
clear
root = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(root, 'Codes')))
tic;
cfg = simulation_config();
N = cfg.N;
k = cfg.k;
g = [1,0,1,1,0,1,1];%c=[c_0,c_1,...,c_m]
snr_dB = cfg.snr_dB;

Rate_Profiling_method = 'GA';
dsnr = cfg.dsnr;
crc_length = 0;

pac = paccode(N,k,g,crc_length,Rate_Profiling_method,dsnr);
n_iter = cfg.n_iter;

frame_errors_count=zeros(1,length(snr_dB));
operation_count_C_c=zeros(1,length(snr_dB));
operation_count_P_c=zeros(1,length(snr_dB));

bit_errors_count=zeros(1,length(snr_dB));
FER=zeros(1,length(snr_dB));
BER=zeros(1,length(snr_dB));
pe=zeros(1,N);
delta=1;
global operation_count_C;
global operation_count_P;
for i=1:length(snr_dB)
    for ii = 1:n_iter(i)
        operation_count_C=0;
        operation_count_P=0;

        u= double(rand(k,1)>0.5);
        x = pac.encode(u);
        sigma = 1/sqrt(2 * pac.rate) * 10^(-snr_dB(i)/20);
        bpsk = 1 - 2 * x;
        noise = randn(N, 1);
        y = bpsk + sigma * noise;
        llr = 2/sigma^2*y;
        d = pac.Fano_decoder(llr,pe,delta);
%         d = pac.SCL_decoder(llr,256);
%         d = pac.Viterbi_decoder(llr,4);

        operation_count_C_c(i)=operation_count_C_c(i)+operation_count_C;
        operation_count_P_c(i)=operation_count_P_c(i)+operation_count_P;

        errs = nnz(u ~= d(:));
        if(errs>0)
            frame_errors_count(i)=frame_errors_count(i)+1;
            bit_errors_count(i)=bit_errors_count(i)+errs;
        end
        if mod(ii, 100) == 0 || ii == n_iter(i)
            display_info(N,k,snr_dB(i),ii,n_iter(i),frame_errors_count(i),bit_errors_count(i),operation_count_C_c(i),operation_count_P_c(i));
        end
    end

end

avg_operation_count_C=operation_count_C_c./n_iter;
avg_operation_count_P=operation_count_P_c./n_iter;
avg_operation_count=avg_operation_count_C+avg_operation_count_P;
FER=frame_errors_count./n_iter;
BER=bit_errors_count./(n_iter.*k);
result_dir = fullfile(root, 'results');
if ~isfolder(result_dir)
    mkdir(result_dir);
end
stamp = datestr(datetime('now'), 'yyyy-mm-dd-HH-MM-SS-FFF');
result_file = fullfile(result_dir, ['PAC_', stamp, '.mat']);
if isfile(result_file)
    error('PAC:ExistingResult', 'Result already exists: %s', result_file);
end
save(result_file)

figure;
semilogy(snr_dB,FER,'-o','LineWidth',1);
grid on;
toc;

function display_info(N,k,snr_dB,iter_count,n_iter,frame_errors_count,bit_errors_count,operation_count_C,operation_count_P)
disp(' ');
disp(['Sim iteration running = ' num2str(iter_count) '/' num2str(n_iter)]);
disp(['N = ' num2str(N) ' K = ' num2str(k)]);
disp('SNR       BLER         BER         avg_C_count         avg_P_count         total_count');
disp(num2str([snr_dB  frame_errors_count./iter_count bit_errors_count./(iter_count*k) operation_count_C./iter_count operation_count_P./iter_count (operation_count_C+operation_count_P)./iter_count]));
disp(' ')
end


