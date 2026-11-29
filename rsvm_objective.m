function fval = rsvm_objective(X,Y,w,b,C,s)
% Evaluate the full objective of RSVM: 0.5||w||^2 + (C/n) sum truncated hinge loss
[n,~] = size(X);
ft = X*w + b;
margin = 1 - Y .* ft;
loss_i = min( max(margin, 0), -s );
reg = 0.5 * norm(w)^2;
fval = reg + (C/n)*sum(loss_i);
end
