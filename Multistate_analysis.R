library(survival)
library(mstate)

## ============================ IMPOSTAZIONI ===================================
setwd("/Users/adrianozaghi/Desktop/ROBA_UNIVERSITa/Synthetic/CODE")
file_real <- "Dati/Cyto_Gen_Clinic_Survs_clustered.csv"
files_syn <- sprintf("Dati/Long_softplus/VAE_all_times_long_softplus_20000_epochs_%d.csv", 1:10)  # un file per modello CV
dir_plots <- "Plots/"
dir_res   <- "Results/"
dir.create(dir_plots, showWarnings = FALSE, recursive = TRUE)
dir.create(dir_res,   showWarnings = FALSE, recursive = TRUE)

TIME_SCALE <- 1                        # 1 se i tempi sono in anni, 365.25 se in giorni
times_rep  <- c(0, 0.5, 1, 2, 3, 5)    # anni a cui riportare i risultati

time_cols   <- c(NA, "CR", "Relapse", "Death_without", "Death_in_CR", "Death_in_Relapse")
status_cols <- c(NA, "CR_stat", "Relapse_stat", "Death_without_stat",
                 "Death_in_CR_stat", "Death_in_Relapse_stat")
states <- c("Hospitalized", "CR", "RL", "Death_without", "Death_in_CR", "Death_in_Relapse")
tmat <- transMat(list(c(2, 4), c(3, 5), 6, c(), c(), c()), names = states)
n_trans <- max(tmat, na.rm = TRUE)

## ============================ DATI ===========================================
read_data <- function(file) {
  d <- read.csv(file)
  miss <- setdiff(c(time_cols[-1], status_cols[-1], "Cluster"), names(d))
  if (length(miss)) stop(file, ": colonne mancanti: ", paste(miss, collapse = ", "))
  d[time_cols[-1]] <- d[time_cols[-1]] / TIME_SCALE
  d
}
syn_names <- paste0("Synthetic_", seq_along(files_syn))
datasets <- c(list(Real = read_data(file_real)),
              setNames(lapply(files_syn, read_data), syn_names))

set.seed(420)
datasets <- lapply(datasets, function(d) if (nrow(d) > 1613) d[sample(nrow(d), 1613), ] else d)

# Traiettorie incoerenti (da controllare soprattutto nei dati sintetici)
check_data <- function(d) {
  s <- d[status_cols[-1]]
  t <- d[time_cols[-1]]
  c(n_patients                   = nrow(d),
    missing_values               = sum(!complete.cases(s, t)),
    status_not_0_1               = sum(!as.matrix(s) %in% c(0, 1)),
    negative_times               = sum(t < 0, na.rm = TRUE),
    CR_and_death_without_CR      = sum(s$CR_stat == 1 & s$Death_without_stat == 1, na.rm = TRUE),
    relapse_without_CR           = sum(s$Relapse_stat == 1 & s$CR_stat == 0, na.rm = TRUE),
    death_in_CR_incoherent       = sum(s$Death_in_CR_stat == 1 &
                                         (s$CR_stat == 0 | s$Relapse_stat == 1), na.rm = TRUE),
    death_in_relapse_no_relapse  = sum(s$Death_in_Relapse_stat == 1 & s$Relapse_stat == 0, na.rm = TRUE),
    relapse_not_after_CR         = sum(s$Relapse_stat == 1 & t$Relapse <= t$CR, na.rm = TRUE),
    death_CR_not_after_CR        = sum(s$Death_in_CR_stat == 1 & t$Death_in_CR <= t$CR, na.rm = TRUE),
    death_RL_not_after_relapse   = sum(s$Death_in_Relapse_stat == 1 &
                                         t$Death_in_Relapse <= t$Relapse, na.rm = TRUE))
}
checks <- sapply(datasets, check_data)
print(checks)
write.csv(checks, paste0(dir_res, "00_data_checks.csv"))

## ============================ FUNZIONI =======================================
prep_long <- function(d) {
  msprep(time = time_cols, status = status_cols, data = d, trans = tmat)
}

# 1) Conteggi delle transizioni
transition_counts <- function(long) {
  do.call(rbind, lapply(seq_len(n_trans), function(k) {
    idx <- which(tmat == k, arr.ind = TRUE)
    x <- long[long$trans == k, ]
    data.frame(trans = k,
               from = states[idx[1]], to = states[idx[2]],
               n_at_risk_ever = nrow(x),
               n_events = sum(x$status),
               pct_events = if (nrow(x)) round(100 * mean(x$status), 1) else NA,
               person_years = round(sum(x$Tstop - x$Tstart), 1))
  }))
}

# 2) Pazienti in ciascuno stato transiente (e sotto osservazione) al tempo t
numbers_at_risk <- function(long) {
  rows <- unique(data.frame(id = long$id, from = long$from,
                            Tstart = long$Tstart, Tstop = long$Tstop))
  out <- expand.grid(time = times_rep, state = 1:3)
  out$n_at_risk <- mapply(function(t, s) {
    sum(rows$from == s & rows$Tstart <= t & rows$Tstop > t)
  }, out$time, out$state)
  out$state <- states[out$state]
  out
}

# 3) Follow-up per paziente
patient_followup <- function(long) {
  time <- tapply(long$Tstop, long$id, max)
  dead <- tapply(long$status == 1 & long$to %in% 4:6, long$id, any)
  data.frame(time = as.numeric(time), dead = as.logical(dead))
}

followup_summary <- function(fu) {
  # Kaplan-Meier inverso: l'evento e' la censura
  rkm <- survfit(Surv(time, !dead) ~ 1, data = fu)
  q <- quantile(rkm, probs = c(0.25, 0.5, 0.75), conf.int = FALSE)
  cens <- fu$time[!fu$dead]
  data.frame(n = nrow(fu), deaths = sum(fu$dead), censored = sum(!fu$dead),
             obs_min = min(fu$time), obs_q25 = quantile(fu$time, 0.25),
             obs_median = median(fu$time), obs_q75 = quantile(fu$time, 0.75),
             obs_max = max(fu$time),
             censored_median = if (length(cens)) median(cens) else NA,
             revKM_q25 = q[1], revKM_median = q[2], revKM_q75 = q[3],
             row.names = NULL)
}

# 4) Probabilita' di occupazione (Aalen-Johansen), partendo da Hospitalized a t = 0
occupation <- function(long) {
  cox <- coxph(Surv(Tstart, Tstop, status) ~ strata(trans), data = long, method = "breslow")
  newd <- data.frame(trans = seq_len(n_trans), strata = seq_len(n_trans))
  msf <- msfit(cox, newdata = newd, trans = tmat)
  probtrans(msf, predt = 0)[[1]]
}

# Valori della funzione a gradini; NA oltre il follow-up osservato
step_at <- function(pt, col, t, tmax) {
  v <- pt[[col]][pmax(findInterval(t, pt$time), 1)]
  v[t > tmax] <- NA
  v
}

occupation_table <- function(pt, tmax) {
  do.call(rbind, lapply(seq_along(states), function(s) {
    p  <- step_at(pt, paste0("pstate", s), times_rep, tmax)
    se <- step_at(pt, paste0("se", s), times_rep, tmax)
    # IC 95% su scala log-log (resta in [0, 1])
    w <- ifelse(p > 0 & p < 1, exp(1.96 * se / (p * abs(log(p)))), NA)
    data.frame(time = times_rep, state = states[s], prob = p, se = se,
               lower = p^w, upper = p^(1 / w))
  }))
}

## ============================ ANALISI ========================================
clusters <- sort(unique(unlist(lapply(datasets, function(d) as.character(d$Cluster)))))
groups <- c("All", clusters)
res <- list()

for (src in names(datasets)) {
  for (g in groups) {
    d <- datasets[[src]]
    if (g != "All") d <- d[which(as.character(d$Cluster) == g), ]
    if (nrow(d) == 0) { message(src, " - gruppo ", g, ": nessun paziente"); next }
    
    long <- prep_long(d)
    fu <- patient_followup(long)
    pt <- tryCatch(occupation(long), error = function(e) {
      message(src, " - gruppo ", g, ": probabilita' non stimate (", conditionMessage(e), ")")
      NULL
    })
    res[[src]][[g]] <- list(
      counts = transition_counts(long),
      risk   = numbers_at_risk(long),
      fu     = fu,
      fu_sum = followup_summary(fu),
      pt     = pt,
      occ    = if (!is.null(pt)) occupation_table(pt, max(fu$time))
    )
  }
}

## ============================ TABELLE ========================================
bind_results <- function(element) {
  do.call(rbind, lapply(names(res), function(src) {
    do.call(rbind, lapply(names(res[[src]]), function(g) {
      x <- res[[src]][[g]][[element]]
      if (is.null(x)) return(NULL)
      cbind(dataset = src, cluster = g, x, row.names = NULL)
    }))
  }))
}
write.csv(bind_results("counts"), paste0(dir_res, "01_transition_counts.csv"),  row.names = FALSE)
write.csv(bind_results("risk"),   paste0(dir_res, "02_numbers_at_risk.csv"),    row.names = FALSE)
write.csv(bind_results("fu_sum"), paste0(dir_res, "03_followup_summary.csv"),   row.names = FALSE)
occ_all <- bind_results("occ")
write.csv(occ_all, paste0(dir_res, "04_state_occupation.csv"), row.names = FALSE)

## ================= CONFRONTO REALE vs SINTETICO (descrittivo) ================
comparison <- do.call(rbind, lapply(syn_names, function(m) {
  do.call(rbind, lapply(groups, function(g) {
    r <- res$Real[[g]]
    s <- res[[m]][[g]]
    if (is.null(r$pt) || is.null(s$pt)) return(NULL)
    horizon <- min(max(r$fu$time), max(s$fu$time), max(times_rep))
    grid <- seq(0, horizon, length.out = 500)
    do.call(rbind, lapply(seq_along(states), function(i) {
      col <- paste0("pstate", i)
      diff <- step_at(s$pt, col, grid, horizon) - step_at(r$pt, col, grid, horizon)
      data.frame(dataset = m, cluster = g, state = states[i], horizon = horizon,
                 mean_abs_diff = mean(abs(diff)), max_abs_diff = max(abs(diff)))
    }))
  }))
}))
write.csv(comparison, paste0(dir_res, "05_real_vs_synthetic.csv"), row.names = FALSE)

## ====================== SINTESI SUI 5 MODELLI CV =============================
# media, SD, minimo e massimo tra i modelli
summarise_models <- function(tab, keys, values) {
  syn <- tab[tab$dataset %in% syn_names, ]
  groups_split <- split(syn, syn[keys], drop = TRUE)
  do.call(rbind, lapply(values, function(v) {
    do.call(rbind, lapply(groups_split, function(x) {
      y <- x[[v]][!is.na(x[[v]])]
      n <- length(y)
      data.frame(x[1, keys, drop = FALSE], variable = v, n_models = n,
                 mean = if (n) mean(y) else NA, sd = if (n > 1) sd(y) else NA,
                 min = if (n) min(y) else NA, max = if (n) max(y) else NA,
                 row.names = NULL)
    }))
  }))
}
save_summary <- function(tab, keys, values, file) {
  write.csv(summarise_models(tab, keys, values), paste0(dir_res, file), row.names = FALSE)
}
save_summary(bind_results("counts"), c("cluster", "trans", "from", "to"),
             c("n_at_risk_ever", "n_events", "pct_events", "person_years"),
             "06_CV_transition_counts.csv")
save_summary(bind_results("risk"), c("cluster", "time", "state"), "n_at_risk",
             "07_CV_numbers_at_risk.csv")
save_summary(bind_results("fu_sum"), "cluster",
             c("n", "deaths", "censored", "obs_median", "revKM_median"),
             "08_CV_followup.csv")
save_summary(occ_all, c("cluster", "time", "state"), "prob",
             "09_CV_state_occupation.csv")

## ============================ FIGURE =========================================
cols <- setNames(c("black", hcl.colors(length(syn_names), "Dark 3")),
                 c("Real", syn_names))

for (g in groups) {
  avail <- names(cols)[sapply(names(cols), function(s) !is.null(res[[s]][[g]]))]
  if (!length(avail)) next
  xmax <- max(sapply(avail, function(s) max(res[[s]][[g]]$fu$time)))
  
  # Probabilita' di occupazione con IC 95% puntuali
  png(paste0(dir_plots, "state_occupation_", g, ".png"), width = 2400, height = 1600, res = 200)
  par(mfrow = c(2, 3), mar = c(4, 4, 2, 1))
  for (i in seq_along(states)) {
    plot(NA, xlim = c(0, xmax), ylim = c(0, 1), main = states[i],
         xlab = "Years since hospitalization", ylab = "State occupation probability")
    for (s in avail) {
      pt <- res[[s]][[g]]$pt
      if (is.null(pt)) next
      p  <- pt[[paste0("pstate", i)]]
      se <- pt[[paste0("se", i)]]
      w <- ifelse(p > 0 & p < 1, exp(1.96 * se / (p * abs(log(p)))), NA)
      lines(pt$time, p, type = "s", col = cols[s], lwd = if (s == "Real") 2.5 else 1)
      if (s == "Real") {   # IC solo per i dati reali, per leggibilita'
        lines(pt$time, p^w, type = "s", col = cols[s], lty = 3)
        lines(pt$time, p^(1 / w), type = "s", col = cols[s], lty = 3)
      }
    }
    if (i == 1) legend("topright", avail, col = cols[avail], lwd = 2, bty = "n")
  }
  dev.off()
  
  # Distribuzione del follow-up: Kaplan-Meier inverso
  png(paste0(dir_plots, "followup_", g, ".png"), width = 1600, height = 1200, res = 200)
  plot(NA, xlim = c(0, xmax), ylim = c(0, 1), main = paste("Follow-up -", g),
       xlab = "Years since hospitalization", ylab = "Proportion still under follow-up (reverse KM)")
  for (s in avail) {
    lines(survfit(Surv(time, !dead) ~ 1, data = res[[s]][[g]]$fu),
          col = cols[s], lwd = 2, conf.int = FALSE)
  }
  legend("topright", avail, col = cols[avail], lwd = 2, bty = "n")
  dev.off()
}

writeLines(capture.output(sessionInfo()), paste0(dir_res, "sessionInfo.txt"))