function [w,b,obj_history] = rsvm_dca_quadprog(X,Y,C,s,max_iter,tol_obj)
% DCA / CCCP outer loop for robust truncated hinge RSVM
[n,d] = size(X);
obj_history = [];

% -------- Initialization: standard SVM solution (quadprog)
[w,b] = svm_dual_quadprog(X,Y,C,ones(n,1));
obj_old = rsvm_objective(X,Y,w,b,C,s);
obj_history(end+1) = obj_old;

for t = 1:max_iter
    ft = X*w + b;
    margin = 1 - Y .* ft;
    wi = double( margin > s );   % DCA weight w_i^{(t)}

    % solve weighted SVM dual QP subproblem by quadprog
    [w_new,b_new] = svm_dual_quadprog(X,Y,C,wi);

    obj_new = rsvm_objective(X,Y,w_new,b_new,C,s);
    obj_history(end+1)=obj_new;

    delta = abs(obj_new - obj_old)/(1+abs(obj_old));
    if(delta < tol_obj)
        w = w_new;
        b = b_new;
        break;
    end
    w = w_new;
    b = b_new;
    obj_old = obj_new;
end
end
