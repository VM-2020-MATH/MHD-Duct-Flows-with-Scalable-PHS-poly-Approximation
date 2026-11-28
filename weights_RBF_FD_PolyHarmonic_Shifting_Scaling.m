function [D,Dxx,Dx,Dy]= weights_RBF_FD_PolyHarmonic_Shifting_Scaling(x,y,IDX,SuppSize)
% Hint: Some parts of this MATLAB code is adopted from the written code by Natasha
% Flyer and her co-authors 

% Inputs: 
% x is a set of trial points
% y is the test point which the approximation should be computed
% IDX represents the indices of trial points for each stencil

% Outputs:
% The differentiation matrices, i.e., D, Dxx, Dx, Dy
% D: related to the discrete form of Identity operator
% Dxx: related to the discrete form of the Laplace-operator
% Dx: related to the discrete form of the first derivative along the
% x-direction
% Dy: related to the discrete form of the first derivative along the
% y-direction

% Use PolyHarmonic radial function and the second derivative in two-dimensional space
EP=1e-12; % Used to avoid any singularities
phi=@(r) r.^4.*(log(r+EP));
phix=@(r,xx) xx.*r.^2.*(4*log(r+EP)+1);
phiy=@(r,yy) yy.*r.^2.*(4*log(r+EP)+1);
d2phi=@(r)   8*r.^2.*(2*log(r+EP)+1);

% Initial weights related to approximations of the Identity and Laplace
% operators and partial derivatives along the x- and y-directions
[N,n] = size(IDX);  
M=length(x);
w=zeros(N,n);  
wxx=zeros(N,n); 
wx=zeros(N,n); 
wy=zeros(N,n);
% Copies the array x (similarly for y) to each worker and returns a constant object
xConst = parallel.pool.Constant(x);
yConst = parallel.pool.Constant(y);
if isempty(gcp('nocreate'))
    parpool;
end
% Main loop over each test point
parfor k= 1:N
    % Trial points in kth stencil
    X=xConst.Value(IDX(k,:),:);
    % Test point, which the approximation is computed at it.
    x1 = yConst.Value(k, :);    
    % The shifted and scaled the stencil points X around x1 by dividing to
    % rho
    rho=SuppSize(k);
    X=(X-x1)/rho;
    % The shifted and scaled test point
    x1=[0 0];
    % Compute distance R and form the matrix P
    R=sqrt((X(:,1)-X(:,1)').^2+(X(:,2)-X(:,2)').^2);
    P=[ones(n,1)  X(:,1)  X(:,2) X(:,1).^2  X(:,1).*X(:,2) X(:,2).^2  X(:,1).^3  X(:,1).^2.*X(:,2) ...
        X(:,1).*X(:,2).^2  X(:,2).^3  X(:,1).^4  X(:,1).^3.*X(:,2)  X(:,1).^2.*X(:,2).^2  X(:,1).*X(:,2).^3 ...
        X(:,2).^4  X(:,1).^5  X(:,1).^4.*X(:,2) X(:,1).^3.*X(:,2).^2  X(:,1).^2.*X(:,2).^3 ...
        X(:,1).*X(:,2).^4  X(:,2).^5  X(:,1).^6  X(:,1).^5.*X(:,2)...
        X(:,1).^4.*X(:,2).^2  X(:,1).^3.*X(:,2).^3  X(:,1).^2.*X(:,2).^4 ...
        X(:,1).*X(:,2).^5  X(:,2).^6];
    % Form the interpolation matrix    
    A=[phi(R) P;P' zeros(28,28)];
    % Compute the distance between the test point and trial points in the
    % stencil
    r=sqrt((x1(:,1)-X(:,1)).^2+(x1(:,2)-X(:,2)).^2);
    
    % Compute the weights (for approximation the identity matrix)
    L=[phi(r);1;x1(:,1);x1(:,2);x1(:,1)^2;x1(:,1)*x1(:,2);x1(:,2)^2;...
        x1(:,1).^3;x1(:,1).^2.*x1(:,2); x1(:,1).*x1(:,2).^2 ; x1(:,2).^3;...
        x1(:,1).^4;x1(:,1).^3.*x1(:,2);x1(:,1).^2.*x1(:,2).^2;x1(:,1).*x1(:,2).^3;x1(:,2).^4;...
        x1(:,1).^5;x1(:,1).^4.*x1(:,2);x1(:,1).^3.*x1(:,2).^2;x1(:,1).^2.*x1(:,2).^3; ...
        x1(:,1).*x1(:,2).^4;x1(:,2).^5;...
        x1(:,1).^6;x1(:,1).^5.*x1(:,2);...
        x1(:,1).^4.*x1(:,2).^2;x1(:,1).^3.*x1(:,2).^3;...
        x1(:,1).^2.*x1(:,2).^4; ...
        x1(:,1).*x1(:,2).^5;x1(:,2).^6];
    W = A\L;
    w(k,:)=W(1:n);
    
    % Compute the weights (for approximating the Laplace operator)
    d2xL=rho^(-2)*[d2phi(r);0;0;0;2;0;2;zeros(22,1)];
    Wxx = A\d2xL;
    wxx(k,:)=Wxx(1:n);
    
   % Compute the weights (for approximating the first derivative along the x-direction)
    dxL=rho^(-1)*[phix(r,x1(:,1)-X(:,1));0;1;zeros(26,1)];
    Wx = A\dxL;
    wx(k,:)=Wx(1:n);
    
    %Compute the weights (for approximating the first derivative along the y-direction)
    dyL=rho^(-1)*[phiy(r,x1(:,2)-X(:,2));0;0;1;zeros(25,1)];
    Wy = A\dyL;
    wy(k,:)=Wy(1:n);
end
% Form the global differentiation matrices
it = (1:N)'; it = it(:,ones(1,n));
D = sparse(it(:),IDX(:),w(:),N,M);
Dxx = sparse(it(:),IDX(:),wxx(:),N,M);
Dx = sparse(it(:),IDX(:),wx(:),N,M);
Dy = sparse(it(:),IDX(:),wy(:),N,M);