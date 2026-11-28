clearvars; close all; clc;
% Spatial step
a=-1; b=1; NN =64; h=(b-a)/NN;
% Hartmann number & Angle
M=100; alp=pi/2; Mx=M*sin(alp); My=M*cos(alp);
% Trial points (a tanh-based grid stretching)
% Find a proper c for computing betax
dd=2; cc=1;
c1=h*M*(dd*(sech(dd)^2/tanh(dd)));
c2=h*M*(cc*(sech(cc)^2/tanh(cc)));
c=(c1+c2)/2; % the mid point of the interval (c1,c2)
% Define the modified function and its derivative
f=@(Q) Q*(sech(Q))^2-(c/(h*max(Mx,My)))*tanh(Q);
syms Q;
df=inline(diff(f(Q),Q),'Q');
% Apply the Newton-Raphson algorithm for finding betax
% Initial guess (this is due to the assumption (betax>0))
Q0=1; ite=0;
while(1)
    Q=Q0-(f(Q0)/df(Q0));
    ite=ite+1;
    disp(ite)
    if norm(Q-Q0,inf)<10^(-12)
        break;
    end
    Q0=Q;
end
QH=Q;  betax=QH;
% Find a proper c for computing betay 
dd=0.001; cc=0.0001;
c1=h*sqrt(M)*(dd*(sech(dd)^2/tanh(dd)));
c2=h*sqrt(M)*(cc*(sech(cc)^2/tanh(cc)));
c=(c1+c2)/2;
% Define the modified function and its derivative
f=@(Q) Q*(sech(Q))^2-(c/(h*max(sqrt(Mx),sqrt(My))))*tanh(Q);
syms Q;
df=inline(diff(f(Q),Q),'Q');
Q0=1; ite=0;
while(1)
    Q=Q0-(f(Q0)/df(Q0));
    ite=ite+1;
    disp(ite)
    if norm(Q-Q0,inf)<10^(-12)
        break;
    end
    Q0=Q;
end
Qs=Q; betay=Qs;
%1D coordinate generation (uniform points)
u=a:h:b;
% Smooth nonlinear mapping: tanh gives nice boundary clustering
fx = @(x) (tanh(betax*x))/tanh(betax);
fy = @(y) (tanh(betay*y))/tanh(betay);
% 2D coordinate generation
[XX,YY] = meshgrid(fx(u), fy(u));
X=[XX(:) YY(:)];
% Choose the interior points
XI=X(X(:,1)>a & X(:,1)<b & X(:,2)>a & X(:,2)<b,:); NI=length(XI);
% Find boundary points
indb1=find(X(:,1)==a);                        Xb1=X(indb1,:); Nb1=length(Xb1);
indb2=find(X(:,1)==b);                        Xb2=X(indb2,:); Nb2=length(Xb2);
indb3=find(X(:,2)==a & X(:,1)>a & X(:,1)<b);  Xb3=X(indb3,:); Nb3=length(Xb3);
indb4=find(X(:,2)==b & X(:,1)>a & X(:,1)<b);  Xb4=X(indb4,:); Nb4=length(Xb4);
Xb=[Xb1;Xb2;Xb3;Xb4]; Nb=length(Xb);
% All Trial (interior and boundary) points
X=[Xb;XI]; N=length(X);

% Compute the fill distance of X for the scale h
sz=[141 141];
[llf,ttf]=meshgrid(linspace(a,b,sz(2)),linspace(a,b,sz(1)));
Xf=[llf(:) ttf(:)];
DM_eva=sqrt((Xf(:,1)-X(:,1)').^2+(Xf(:,2)-X(:,2)').^2);
h=max(min(DM_eva'));
% Construct all required differentiation matrices form (PHS+poly approximation)
% Use Knnsearch algorithm
ns=120;                    % The number of trial points in each stencil
Mdl = KDTreeSearcher(X);
[IDX,dist]= knnsearch(Mdl,[X(:,1),X(:,2)],'K',ns);
SuppSize = max(dist,[],2);
[A,Axx,Ax,Ay]=weights_RBF_FD_PolyHarmonic_Shifting_Scaling(X,X,IDX,SuppSize);

% The coefficient matrix related to discretization of the decoupled
% equation
ATUbif=Axx(Nb+1:N,:)+Mx*Ax(Nb+1:N,:)+My*Ay(Nb+1:N,:); % For U
ATU=[A(1:Nb,:);ATUbif];
ATU=sparse(ATU);

ATHbif=Axx(Nb+1:N,:)-Mx*Ax(Nb+1:N,:)-My*Ay(Nb+1:N,:); % For H
ATH=[A(1:Nb,:);ATHbif];
ATH=sparse(ATH);

% Use the Reverse Cuthill-McKee reordering algorithm for ATU and ATH
% matrices
p = symrcm(ATU); RU = ATU(p,p);
q = symrcm(ATH); RH = ATH(q,q);

% Solve the obtained two separate linear system of algebraic equations
rhsU=[zeros(Nb,1);-ones(NI,1)];
rhsU=sparse(rhsU(p));
UU=RU\rhsU;
U(p)=UU;

rhsH=[zeros(Nb,1);-ones(NI,1)];
rhsH=sparse(rhsH(q));
HH=RH\rhsH;
H(q)=HH;

% Approximate solutions to the velocity (V) and magnetic (B) fields
V=(U(1:N)+H(1:N))/2;
B=(U(1:N)-H(1:N))/2;
% Compute the approximate solutions at test points.
xx=[ll(:) tt(:)];
Mbar=sz(1)*sz(2);
Mdl = KDTreeSearcher(X);
[IDXI,dist] = knnsearch(Mdl,[xx(:,1),xx(:,2)],'K',ns);
SuppSize = max(dist,[],2);
[AI,~,~,~]=weights_RBF_FD_PolyHarmonic_Shifting_Scaling(X,xx,IDXI,SuppSize);

% Make the approximate solutions at test points
uapp=AI(:,1:N)*V';              sigmaapp=AI(:,1:N)*B';    
uu=reshape(uapp,sz);            sigmasigma=reshape(sigmaapp,sz);
% Back to the matrix form for test points xx as a vector
yy=reshape(xx(:,2),sz);         
xx=reshape(xx(:,1),sz);
kp1=0;  kS=2; % The counters for drawing subplot
kp1=kp1+1;
subplot(1,kS,kp1),contour(xx,yy,uu,30)
shading interp;
title('velocity field');
colormap jet;
colorbar;

kp2=kp1+1;
subplot(1,kS,kp2),contour(xx,yy,sigmasigma,30)
shading interp;
title('magnetic field');
colormap jet;
colorbar;
