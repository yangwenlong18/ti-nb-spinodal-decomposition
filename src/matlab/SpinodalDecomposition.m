clear;
clc;
close all;

%% ===== Spinodal decomposition + elastic energy =====

% -----------------------------
% Chemical free energy parameters
% -----------------------------
ca = 0.55;
cb = 0.45;
rhos = 5;
kappa = 2;
M = 5;

c0 = 0.5;
eps0 = 0.01;
%% ===== NEW: Oxygen parameters =====

o0 = 0.02;      % Average oxygen concentration
alphaO = 25;  % Dimensionless oxygen-chemistry coupling strength

% -----------------------------
% Elastic coupling parameters
% -----------------------------
% Eigenstrain: epsilon0 = beta * (c - c0)
beta   = 0.02;   % Misfit/eigenstrain coefficient
lambda = 20;     % Lame constant
mu     = 20;     % Shear modulus

% To strengthen elastic effects, try beta = 0.04 or 0.06.
% If the calculation becomes unstable, reduce beta or dt.

% -----------------------------
% Domain and grid
% -----------------------------
Lx = 200;
Ly = 200;

Nx = 128;
Ny = 128;

dx = Lx / Nx;
dy = Ly / Ny;

x = (0:Nx-1) * dx;
y = (0:Ny-1) * dy;

[X, Y] = meshgrid(x, y);

% -----------------------------
% Initial condition
% -----------------------------
phi0 = cos(0.105*X).*cos(0.11*Y) ...
    + (cos(0.13*X).*cos(0.087*Y)).^2 ...
    + cos(0.025*X-0.15*Y).*cos(0.07*X-0.02*Y);

phi0 = phi0 - mean(phi0,'all');   

c = c0 + eps0 * phi0;

% Average metal composition used as the elastic reference state
cbar = mean(c, 'all');

%% ===== Fixed oxygen field =====
% Oxygen is treated as a uniform, fixed interstitial field.
% It does not diffuse or affect the physics yet.
o = o0 * ones(Ny, Nx);
fprintf('Fixed oxygen field: mean = %.6f, min = %.6f, max = %.6f\n', ...
mean(o, 'all'), min(o, [], 'all'), max(o, [], 'all'));


% -----------------------------
% Chemical free energy
% f(c) = rhos (c-ca)^2 (c-cb)^2
% -----------------------------
% ===== Oxygen-dependent chemical free energy =====
% Oxygen is fixed, but it increases the chemical driving force
% for composition modulation in this phenomenological model.

rhos_eff = rhos .* (1 + alphaO .* o);

fchem = @(c) rhos_eff .* (c - ca).^2 .* (c - cb).^2;

dfdc = @(c) 2 .* rhos_eff .* ...
(c - ca) .* (c - cb) .* (2 .* c - ca - cb);


% -----------------------------
% FFT wave numbers: periodic BC
% -----------------------------
kx = (2*pi/Lx) * [0:(Nx/2-1), (-Nx/2):-1];
ky = (2*pi/Ly) * [0:(Ny/2-1), (-Ny/2):-1];

[KX, KY] = meshgrid(kx, ky);

k2 = KX.^2 + KY.^2;
k4 = k2.^2;

% -----------------------------
% Time settings
% -----------------------------
dt = 0.1;
tEnd = 3000;

nSteps = ceil(tEnd / dt);

% Semi-implicit denominator for Cahn-Hilliard equation
den = 1 + dt * M * kappa * k4;

% -----------------------------
% Save settings
% -----------------------------
saveEvery = 100;
nSave = floor(nSteps / saveEvery) + 1;

T     = zeros(nSave, 1);
Ftot  = zeros(nSave, 1);
Fch   = zeros(nSave, 1);
Fgrad = zeros(nSave, 1);
Fel   = zeros(nSave, 1);
% NEW: store average concentration for mass-conservation check
Cmean = zeros(nSave,1);
% NEW: store composition fluctuation amplitude
Cstd = zeros(nSave,1);
idx = 1;

% -----------------------------
% Initial elastic energy
% -----------------------------
[~, Fel_now] = elastic_mu_isotropic(c, cbar, beta, lambda, mu, KX, KY, dx, dy);

[Fch(1), Fgrad(1), Ftot(1)] = total_energy( ...
    c, fchem, kappa, KX, KY, dx, dy, Fel_now);

Fel(1) = Fel_now;
T(1) = 0;
% NEW: record initial average concentration
Cmean(1) = mean(c,'all');
% NEW: record initial composition fluctuation amplitude
Cstd(1) = std(c,0,'all');
%% ===== Main time loop =====
for n = 1:nSteps

    % Elastic contribution to chemical potential
    [mu_el, ~] = elastic_mu_isotropic( ...
c, cbar, beta, lambda, mu, KX, KY, dx, dy);


    % Fourier transform of concentration
    chat = fft2(c);

    % Explicit nonlinear chemical potential:
    % chemical free energy + elastic energy
    ghat = fft2(dfdc(c) + mu_el);

    % Semi-implicit Cahn-Hilliard update
    chat = (chat - dt * M * k2 .* ghat) ./ den;

    % Transform back to real space
    c = real(ifft2(chat));

    % Save data and update figure
    if mod(n, saveEvery) == 0

        idx = idx + 1;
        T(idx) = n * dt;
           % NEW: record average concentration at this saved time
    Cmean(idx) = mean(c,'all');
% NEW: record composition fluctuation amplitude
Cstd(idx) = std(c,0,'all');
        [~, Fel_now] = elastic_mu_isotropic( ...
c, cbar, beta, lambda, mu, KX, KY, dx, dy);


        [Fch(idx), Fgrad(idx), Ftot(idx)] = total_energy( ...
            c, fchem, kappa, KX, KY, dx, dy, Fel_now);

        Fel(idx) = Fel_now;

        figure(1);
        clf;

        imagesc(x, y, c);
        axis image;
        set(gca, 'YDir', 'normal');
        colorbar;
        xlabel('x');
        ylabel('y');
        title(sprintf('Spinodal decomposition + elastic coupling, t = %.1f', T(idx)));

        drawnow;
    end
end

%% ===== Plot energy evolution =====
figure;

plot(T, Ftot, 'k-', 'LineWidth', 1.8);
hold on;

plot(T, Fch, 'b--', 'LineWidth', 1.4);
plot(T, Fgrad, 'r-.', 'LineWidth', 1.4);
plot(T, Fel, 'm:', 'LineWidth', 1.8);

xlabel('Time');
ylabel('Energy');

legend('Total', 'Chemical', 'Gradient', 'Elastic', 'Location', 'best');
title('Energy evolution');
grid on;

%% ===== Fourier analysis of final pattern =====
Ck = fft2(c - mean(c(:)));
Sk = fftshift(abs(Ck).^2);

figure;
imagesc(Sk);
axis image;
set(gca, 'YDir', 'normal');
colorbar;
title('Final power spectrum / structure factor');
%% ===== NEW: Mass conservation check =====
% This does not change the physical model.
% It checks whether average composition remains constant.

figure;
plot(T, Cmean - cbar, 'LineWidth', 1.5);
yline(0,'k--');
xlabel('Time');
ylabel('mean(c) - cbar');
title('Mass conservation check');
grid on;

fprintf('Maximum mass-conservation error = %.3e\n', ...
    max(abs(Cmean - cbar)));
%% ===== NEW: Composition fluctuation amplitude =====
% Larger Cstd means stronger composition separation.
% Smaller Cstd means a more uniform composition field.

figure;
plot(T, Cstd, 'LineWidth', 1.5);
xlabel('Time');
ylabel('std(c)');
title(sprintf('Composition fluctuation amplitude (beta = %.3f)', beta));
grid on;

fprintf('Final composition fluctuation amplitude = %.6e\n', Cstd(end));
%% ===== NEW: Save results for beta comparison =====
% This does not change the simulation.
% It saves:
% T       : time history
% Cstd    : composition fluctuation amplitude
% beta    : elastic-misfit coefficient
% c_final : final concentration field for morphology comparison
% cbar    : average composition

c_final = c;

resultFile = sprintf( ...
'O1_beta_%0.2f_O%0.3f_alphaO_%0.1f.mat', ...
beta, o0, alphaO);

save(resultFile, 'T', 'Cstd', 'beta', 'c_final', 'cbar', ...
'o', 'o0', 'alphaO', 'rhos_eff', ...
'Ftot', 'Fch', 'Fgrad', 'Fel');



fprintf('Saved comparison data: %s\n', resultFile);

%% ===== Local functions =====

function [mu_el, Fel] = elastic_mu_isotropic(c, c0, beta, lambda, mu, KX, KY, dx, dy)
% Simplified 2D isotropic coherent elasticity with periodic BC.
%
% Eigenstrain:
% epsilon0_xx = epsilon0_yy = beta * (c - c0)
% epsilon0_xy = 0
%
% Outputs:
% mu_el : elastic contribution to chemical potential
% Fel   : total elastic energy

    eta = c - c0;
    etahat = fft2(eta);

    k2 = KX.^2 + KY.^2;
    mask = (k2 > 0);

    % Fourier-space displacement fields
    ux_hat = zeros(size(c));
    uy_hat = zeros(size(c));

    A0 = 2 * beta * (lambda + mu) / (lambda + 2 * mu);

    ux_hat(mask) = -1i .* A0 .* ...
        (KX(mask) ./ k2(mask)) .* etahat(mask);

    uy_hat(mask) = -1i .* A0 .* ...
        (KY(mask) ./ k2(mask)) .* etahat(mask);

    % Total strain from displacement field
    exx = real(ifft2(1i .* KX .* ux_hat));
    eyy = real(ifft2(1i .* KY .* uy_hat));

    exy = real(ifft2(0.5i .* ...
        (KY .* ux_hat + KX .* uy_hat)));

    % Eigenstrain
    e0xx = beta .* eta;
    e0yy = beta .* eta;
    e0xy = zeros(size(c));

    % Elastic strain
    eel_xx = exx - e0xx;
    eel_yy = eyy - e0yy;
    eel_xy = exy - e0xy;

    % Trace of elastic strain
    tr_eel = eel_xx + eel_yy;

    % Stress: isotropic linear elasticity
    sigma_xx = lambda .* tr_eel + 2 .* mu .* eel_xx;
    sigma_yy = lambda .* tr_eel + 2 .* mu .* eel_yy;
    sigma_xy = 2 .* mu .* eel_xy;

    % Elastic contribution to chemical potential
    mu_el = -beta .* (sigma_xx + sigma_yy);

    % Elastic energy density
    fel_density = 0.5 .* ( ...
        sigma_xx .* eel_xx ...
      + sigma_yy .* eel_yy ...
      + 2 .* sigma_xy .* eel_xy);

    % Total elastic energy
    Fel = sum(fel_density(:)) * dx * dy;
end

function [Fch, Fgrad, Ftot] = total_energy(c, fchem, kappa, KX, KY, dx, dy, Fel)

    gradx = real(ifft2(1i .* KX .* fft2(c)));
    grady = real(ifft2(1i .* KY .* fft2(c)));

    Fch = sum(fchem(c), 'all') * dx * dy;

    Fgrad = 0.5 * kappa * ...
        sum((gradx.^2 + grady.^2), 'all') * dx * dy;

    Ftot = Fch + Fgrad + Fel;
end