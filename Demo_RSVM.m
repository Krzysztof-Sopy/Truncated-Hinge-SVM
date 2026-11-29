clear; clc; close all; rng(0);

%% ==========1 Load data X(feature), Y(label ¡À1) ==========
X = importdata('X.txt');
Y = importdata('Y.txt');
Y = Y(:);
n_all = size(X,1);

%% Z_score standardization (as paper real_data experiment)
X = zscore(X);

%% ==========Train_test split 80_20==========
c = cvpartition(n_all,'HoldOut',0.20);
X_train = X(c.training,:);
Y_train = Y(c.training);
X_test  = X(c.test,:);
Y_test  = Y(c.test);

%% RSVM hyper_parameters
C = 1;
s = -1;             % truncation threshold for binary case
max_dca_iter = 30;
tol_obj = 1e-3;

%% Run DCA_CCCP with quadprog
[w_rsvm,b_rsvm,obj_history] = rsvm_dca_quadprog(X_train,Y_train,C,s,max_dca_iter,tol_obj);

%% Prediction
f_train = X_train * w_rsvm + b_rsvm;
y_pred_train = sign(f_train);

f_test  = X_test  * w_rsvm + b_rsvm;
y_pred_test  = sign(f_test);

%% Evaluate metrics
tp = sum((y_pred_test==1)&(Y_test==1));
tn = sum((y_pred_test==-1)&(Y_test==-1));
fp = sum((y_pred_test==1)&(Y_test==-1));
fn = sum((y_pred_test==-1)&(Y_test==1));

CA_test  = (tp+tn)/(tp+tn+fp+fn)*100;
SE_test  = tp/(tp+fn)*100;
SP_test  = tn/(tn+fp)*100;
MCC_num = tp*tn - fp*fn;
MCC_den = sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn));
if MCC_den ~= 0
    MCC_test = MCC_num / MCC_den;
else
    MCC_test = 0;
end

fprintf('\n==== RSVM Test Results s=%.2f C=%.2f====\n',s,C);
fprintf('Test accuracy = %.2f %% \n',CA_test);
fprintf('Sensitivity   = %.2f %% \n',SE_test);
fprintf('Specificity   = %.2f %% \n',SP_test);
fprintf('MCC           = %.4f \n',MCC_test);
