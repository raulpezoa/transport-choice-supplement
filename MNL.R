# ============================================================================
# REPLICATION CODE FOR:
# "Mode choice between metro, bus, and ride-hailing: 
#  Revealed preference evidence with crowding effects"
# ============================================================================

# Load required libraries
library(mlogit)
library(maxLik)
library(Rcpp)

# Source C++ functions and R helper functions
sourceCpp("./functions.cpp")
source("./random_number_generation.R")

# ============================================================================
# 1. DATA PREPARATION
# ============================================================================

# Load data
dat <- read.csv("Dataset_Paper.csv")
dat$MetroTravelTimeVariance <- rep(0, nrow(dat))
dat$RHCrowdingAvg <- rep(0, nrow(dat))

# Basic dataset information
NOBS <- nrow(dat)
NALT <- 3  # Three alternatives: Metro, RH (Ride-Hailing), Bus

# ============================================================================
# 2. FIRST STAGE REGRESSIONS (Instrumental Variables)
# ============================================================================

cat("\n=== FIRST STAGE REGRESSIONS ===\n")

# Regression 1: Metro Crowding
regression1 <- lm(MetroCrowding ~ as.factor(Hour) + OfficeCommercialLandPath, 
                  data = dat)
cat("\nMetro Crowding Regression:\n")
print(summary(regression1))

# Regression 2: Bus Crowding
regression2 <- lm(BusCrowding ~ as.factor(Hour) + OfficeCommercialLandPath, 
                  data = dat)
cat("\nBus Crowding Regression:\n")
print(summary(regression2))

# Regression 3: RH Fare
regression3 <- lm(RHFare ~ ActiveWorkersOrigin + OfficeCommercialLandPath + 
                    ActiveWorkersDestination + as.factor(Hour), 
                  data = dat)
cat("\nRide-Hailing Fare Regression:\n")
print(summary(regression3))

# Store residuals for control function approach
dat$Residuals_RH <- regression3$residuals
dat$Residuals_Metro <- regression1$residuals
dat$Residuals_Bus <- regression2$residuals

# ============================================================================
# 3. PREPARE VARIABLES FOR DISCRETE CHOICE MODEL
# ============================================================================

# Alternative-specific constants (ASCs)
ALT_RH    <- cbind(rep(1, NOBS), rep(0, NOBS), rep(0, NOBS))  # RH ASC
ALT_METRO <- cbind(rep(0, NOBS), rep(1, NOBS), rep(0, NOBS))  # Metro ASC
ALT_BUS   <- cbind(rep(0, NOBS), rep(0, NOBS), rep(1, NOBS))  # Bus ASC

# Trip attributes (alternative-specific)
FARE    <- as.matrix(dat[, c("RHFare", "MetroFare", "BusFare")])
TTIME   <- as.matrix(dat[, c("RHTravelTime", "MetroTravelTime", "BusTravelTime")])
WTIME   <- as.matrix(dat[, c("RHWaitingTime", "MetroWaitingTime", "BusWaitingTime")])
TRANSF  <- as.matrix(cbind(rep(0, NOBS), dat[, c("MetroTransfers", "BusTransfers")]))
CROWD   <- as.matrix(cbind(rep(0, NOBS), dat[, c("MetroCrowding", "BusCrowding")]))
CROWDT  <- as.matrix(dat[, c("RHCrowdingTime", "MetroCrowdingTime", "BusCrowdingTime")])

# Sociodemographic variables
SCHOOL  <- as.matrix(cbind(dat$SchoolingOrigin, rep(0, NOBS), rep(0, NOBS)))

# Control function residuals
CTR_RH    <- as.matrix(cbind(dat$Residuals_RH, rep(0, NOBS), rep(0, NOBS)))
CTR_METRO <- as.matrix(cbind(rep(0, NOBS), dat$Residuals_Metro, rep(0, NOBS)))
CTR_BUS   <- as.matrix(cbind(rep(0, NOBS), rep(0, NOBS), dat$Residuals_Bus))

# Distance
DISTANCE <- dat$Distance

# Choice indicator matrix (1 if alternative chosen, 0 otherwise)
MAT_CHOICE <- cbind(dat$Choice == 2, dat$Choice == 1, dat$Choice == 3) * 1

# ============================================================================
# 4. MODEL SPECIFICATION
# ============================================================================

# Initial parameter values
par0 <- rep(0, 16)
names(par0) <- c("Bus", "Metro", "CTR_RH", "CTR_Metro", "CTR_Bus", 
                 "Schooling", "Fare", "TravelTime", "WaitingTime", 
                 "Transfers", "CrowdingTime", 
                 "SD_Fare", "SD_TravelTime", "SD_WaitingTime", 
                 "SD_Transfers", "SD_CrowdingTime")

# Organize variables for estimation
rvars <- cbind(FARE, TTIME, WTIME, TRANSF, CROWDT)  # Random parameters
fvars <- cbind(ALT_BUS, ALT_METRO, CTR_RH, CTR_METRO, CTR_BUS, SCHOOL)  # Fixed parameters

# Number of random parameters
NRPAR <- 5

# Generate random draws for mixed logit (using Halton sequences)
MXNREP <- 150  # Number of draws per observation
MXEPSILON <- mi.make.random.nb(MXNREP * NOBS, NRPAR, halton = NULL)
IDX_MXEPSILON <- rep(seq(0, (NOBS - 1) * MXNREP, MXNREP), MXNREP) + 
  rep(1:MXNREP, each = NOBS)
MXEPSILON <- MXEPSILON[IDX_MXEPSILON, ]
co <- maxControl(printLevel = 2)

# ============================================================================
# 5. MODEL ESTIMATION
# ============================================================================
# -----------------------------------------------------------------------------
# Model 1: Multinomial Logit WITHOUT Crowding Effects
# -----------------------------------------------------------------------------
cat("\nEstimating Model 1: MNL without crowding effects...\n")

mnlogit_nocrowd <- maxLik(
  logLik = loglik_mxl, 
  grad = loglik_mxl_score, 
  start = par0, 
  control = co, 
  method = "BFGS", 
  iterlim = 1000, 
  nrep_rp = 1,  # Using 1 repetition makes this a standard MNL
  fvars = fvars, 
  rvars = rvars, 
  epsilon = MXEPSILON, 
  disp = matrix(1, NOBS, NALT), 
  mchoice = MAT_CHOICE, 
  nfixpar = 6, 
  nrpar = NRPAR,
  fixed = c(4, 5, 11:16)  # Fix control functions and all SD parameters
)
print(summary(mnlogit_nocrowd))

# -----------------------------------------------------------------------------
# Model 2: Multinomial Logit WITH Crowding Effects
# -----------------------------------------------------------------------------
cat("\nEstimating Model 2: MNL with crowding effects...\n")

mnlogit_crowd <- maxLik(
  logLik = loglik_mxl, 
  grad = loglik_mxl_score, 
  start = par0, 
  control = co, 
  method = "BFGS", 
  iterlim = 1000, 
  nrep_rp = 1,
  fvars = fvars, 
  rvars = rvars, 
  epsilon = MXEPSILON, 
  disp = matrix(1, NOBS, NALT), 
  mchoice = MAT_CHOICE, 
  nfixpar = 6, 
  nrpar = NRPAR,
  fixed = 12:16  # Fix only SD parameters (allow crowding effect)
)
print(summary(mnlogit_crowd))

# ============================================================================
# 6. BOOTSTRAP FOR STANDARD ERRORS
# ============================================================================

# Function to run one bootstrap iteration
run_joint_bootstrap <- function(k, start_params, fixed_params, model_name = "") {
  if(model_name != "") cat(paste("Bootstrap iteration:", k, "-", model_name, "\n"))
  else cat(paste("Bootstrap iteration:", k, "\n"))
  
  # Sample with replacement
  sample_k <- sample(1:NOBS, NOBS, replace = TRUE)
  dat_boot <- dat[sample_k, ]
  NOBS_boot <- nrow(dat_boot)
  
  # First stage regressions with bootstrapped data
  reg1_boot <- lm(MetroCrowding ~ as.factor(Hour) + OfficeCommercialLandPath, 
                  data = dat_boot)
  reg2_boot <- lm(BusCrowding ~ as.factor(Hour) + OfficeCommercialLandPath, 
                  data = dat_boot)
  reg3_boot <- lm(RHFare ~ ActiveWorkersOrigin + OfficeCommercialLandPath + 
                    ActiveWorkersDestination + as.factor(Hour), 
                  data = dat_boot)
  
  dat_boot$Residuals_RH <- reg3_boot$residuals
  dat_boot$Residuals_Metro <- reg1_boot$residuals
  dat_boot$Residuals_Bus <- reg2_boot$residuals
  
  # Reconstruct variables with bootstrapped data
  ALT_RH_boot    <- cbind(rep(1, NOBS_boot), rep(0, NOBS_boot), rep(0, NOBS_boot))
  ALT_METRO_boot <- cbind(rep(0, NOBS_boot), rep(1, NOBS_boot), rep(0, NOBS_boot))
  ALT_BUS_boot   <- cbind(rep(0, NOBS_boot), rep(0, NOBS_boot), rep(1, NOBS_boot))
  
  FARE_boot   <- as.matrix(dat_boot[, c("RHFare", "MetroFare", "BusFare")])
  TTIME_boot  <- as.matrix(dat_boot[, c("RHTravelTime", "MetroTravelTime", "BusTravelTime")])
  WTIME_boot  <- as.matrix(dat_boot[, c("RHWaitingTime", "MetroWaitingTime", "BusWaitingTime")])
  TRANSF_boot <- as.matrix(cbind(rep(0, NOBS_boot), dat_boot[, c("MetroTransfers", "BusTransfers")]))
  CROWDT_boot <- as.matrix(dat_boot[, c("RHCrowdingTime", "MetroCrowdingTime", "BusCrowdingTime")])
  SCHOOL_boot <- as.matrix(cbind(dat_boot$SchoolingOrigin, rep(0, NOBS_boot), rep(0, NOBS_boot)))
  
  CTR_RH_boot    <- as.matrix(cbind(dat_boot$Residuals_RH, rep(0, NOBS_boot), rep(0, NOBS_boot)))
  CTR_METRO_boot <- as.matrix(cbind(rep(0, NOBS_boot), dat_boot$Residuals_Metro, rep(0, NOBS_boot)))
  CTR_BUS_boot   <- as.matrix(cbind(rep(0, NOBS_boot), rep(0, NOBS_boot), dat_boot$Residuals_Bus))
  
  MAT_CHOICE_boot <- cbind(dat_boot$Choice == 2, dat_boot$Choice == 1, dat_boot$Choice == 3) * 1
  
  rvars_boot <- cbind(FARE_boot, TTIME_boot, WTIME_boot, TRANSF_boot, CROWDT_boot)
  fvars_boot <- cbind(ALT_BUS_boot, ALT_METRO_boot, CTR_RH_boot, CTR_METRO_boot, CTR_BUS_boot, SCHOOL_boot)
  
  # Estimate model
  boot_model <- maxLik(
    logLik = loglik_mxl, 
    grad = loglik_mxl_score, 
    start = start_params,
    control = co,
    method = "BFGS", 
    iterlim = 1000,
    nrep_rp = 1,
    fvars = fvars_boot,
    rvars = rvars_boot,
    epsilon = MXEPSILON,
    disp = matrix(1, NOBS_boot, NALT), 
    mchoice = MAT_CHOICE_boot,
    nfixpar = 6,
    nrpar = NRPAR,
    fixed = fixed_params
  )
  
  return(boot_model$estimate)
}

# Run bootstrap
cat("\n=== BOOTSTRAP ESTIMATION ===\n")
co <- maxControl(printLevel = 0)
n_boot <- 100
set.seed(123)

# Bootstrap Model 2 (with crowding)
cat("\nBootstrapping Model 2 (with crowding effects)...\n")
results_crowd <- do.call(rbind, lapply(1:n_boot, run_joint_bootstrap, 
                                       start_params = mnlogit_crowd$estimate,
                                       fixed_params = 12:16,
                                       model_name = "CROWD"))

# Bootstrap Model 1 (without crowding)
cat("\nBootstrapping Model 1 (no crowding effects)...\n")
results_nocrowd <- do.call(rbind, lapply(1:n_boot, run_joint_bootstrap, 
                                         start_params = mnlogit_nocrowd$estimate,
                                         fixed_params = c(4, 5, 11:16),
                                         model_name = "NOCROWD"))

# Calculate bootstrap standard errors and t-statistics
boot_se_crowd <- apply(results_crowd, 2, sd)
boot_se_nocrowd <- apply(results_nocrowd, 2, sd)

boot_t_crowd <- mnlogit_crowd$estimate / boot_se_crowd
boot_t_nocrowd <- mnlogit_nocrowd$estimate / boot_se_nocrowd

# ============================================================================
# 7. DISPLAY FINAL RESULTS
# ============================================================================

cat("\n=== FINAL RESULTS ===\n")

cat("\n--- Model 1: MNL without Crowding ---\n")
cat("\nParameter Estimates:\n")
print(data.frame(
  Parameter = names(mnlogit_nocrowd$estimate),
  Estimate = mnlogit_nocrowd$estimate,
  SE = boot_se_nocrowd,
  t_stat = boot_t_nocrowd
))

cat("\n--- Model 2: MNL with Crowding ---\n")
cat("\nParameter Estimates:\n")
print(data.frame(
  Parameter = names(mnlogit_crowd$estimate),
  Estimate = mnlogit_crowd$estimate,
  SE = boot_se_crowd,
  t_stat = boot_t_crowd
))

cat("\n=== ESTIMATION COMPLETE ===\n")
cat("Log-likelihood (Model 1):", mnlogit_nocrowd$maximum, "\n")
cat("Log-likelihood (Model 2):", mnlogit_crowd$maximum, "\n")
cat("LR test statistic:", 2 * (mnlogit_crowd$maximum - mnlogit_nocrowd$maximum), "\n")
