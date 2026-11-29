function [w,b] = svm_dual_quadprog(X,Y,C,wi)
% Dual QP solver for weighted SVM using quadprog
% min 0.5*alpha'*H*alpha - ones(1,n)*alpha
% s.t. Y'*alpha = 0;  0 ¡Ü alpha_i ¡Ü C*wi(i)
[n,~]=size(X);
H = (Y*Y').*(X*X');
f = -ones(n,1);

% equality constraint: Y'*alpha =0
Aeq = Y';
beq = 0;

% bounds  0 ¡Ü ¦Á_i ¡Ü C*wi(i)
lb = zeros(n,1);
ub = C .* wi;

%% quadprog setup
opts = optimoptions('quadprog','Algorithm','interior-point-convex','Display','off');
[alpha,~,exitflag,~] = quadprog(H,f,[],[],Aeq,beq,lb,ub,[],opts);

if exitflag < 0
    warning('quadprog QP sub_problem infeasible or failed');
end

% recover w
w = X'*(alpha .* Y);

% compute bias b via KKT condition
idx_sv = find( alpha>1e-8 & alpha < C*wi-1e-8 );
if ~isempty(idx_sv)
    i0 = idx_sv(1);
    b = Y(i0) - X(i0,:)*w;
else
    b = 0;
end
end
