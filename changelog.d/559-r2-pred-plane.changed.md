A 0.4.0 Reference-Completed component can hold a `uint8` `r2_pred` plane (fill 255) where it
holds `imputed` today, and `validate` judges it with the rules that judge `imputed`: a cell is
imputed when its code is not 255. It refuses a code of 0, a code where Z or SE is missing, an
`r2_pred` plane that is not `uint8`, and a component carrying both an `imputed` and an `r2_pred`
plane. 0.3.x `imputed` validates as before.
